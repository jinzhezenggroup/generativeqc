#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "f12/generated_smooth_local_triples_cpu.hpp"
#include "f12/generated_smooth_sparse_cc_cpu.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_sparse_internal.hpp"

namespace generativeqc::local_cc::sparse_detail {
namespace {

using namespace detail;
using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
  return std::chrono::duration<double>(t1 - t0).count();
}

void ensure_arena(std::vector<double>& arena, std::size_t required) {
  if (arena.size() < required) arena.resize(required, 0.0);
}

/** Exact degeneracy-safe reverse-mode VJP of symmetric eigendecomposition A = V diag(lam) V^T.
 *  Columns of eig.vectors [dim, dim] are eigenvectors. Given cotangent bar_vecs [dim, dim]
 *  and bar_vals [dim], returns symmetric bar_A [dim, dim]. */
std::vector<double> sym_eigen_vjp(const tensor::CpuSymmetricEigenResult& eig,
                                  const std::vector<double>& bar_vecs,
                                  const std::vector<double>& bar_vals, std::size_t dim,
                                  const tensor::CpuLinalgPlan& plan, std::size_t& flops_acc) {
  std::vector<double> bar_a(dim * dim, 0.0);
  if (dim == 0) return bar_a;
  std::vector<double> m_mat(dim * dim, 0.0);
  if (!bar_vecs.empty()) {
    tensor::cpu_gemm('T', 'N', dim, dim, dim, eig.vectors.data(), bar_vecs.data(), m_mat.data(),
                     1.0, 0.0, plan);
    flops_acc += 2 * dim * dim * dim;
  }
  std::vector<double> g_mat(dim * dim, 0.0);
  for (std::size_t a = 0; a < dim; ++a) {
    if (!bar_vals.empty()) g_mat[a * dim + a] = bar_vals[a];
    for (std::size_t b = a + 1; b < dim; ++b) {
      const double diff = eig.values[b] - eig.values[a];
      if (std::abs(diff) > 1.0e-12) {
        const double val = (m_mat[a * dim + b] - m_mat[b * dim + a]) / (2.0 * diff);
        g_mat[a * dim + b] = val;
        g_mat[b * dim + a] = val;
      }
    }
  }
  std::vector<double> tmp(dim * dim, 0.0);
  tensor::cpu_gemm('N', 'N', dim, dim, dim, eig.vectors.data(), g_mat.data(), tmp.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', dim, dim, dim, tmp.data(), eig.vectors.data(), bar_a.data(), 1.0, 0.0,
                   plan);
  flops_acc += 4 * dim * dim * dim;
  return bar_a;
}

/** Exact Daleckii-Krein reverse-mode pullback of W_metric = J_kept^{-1/2} = S_kept lam^{-1/2}
 * S_kept^T (and optional retained projector P_proj = S_kept S_kept^T and J_kept = S_kept lam
 * S_kept^T) into symmetric bar_J [naux, naux]. */
void pullback_global_metric_spectral(const SmoothDfRhfRef& ref,
                                     const std::vector<double>& bar_w_metric,
                                     const std::vector<double>& bar_p_proj,
                                     const std::vector<double>& bar_j_kept,
                                     std::vector<double>& bar_j_ao_extra,
                                     const tensor::CpuLinalgPlan& plan, std::size_t& flops_acc) {
  const std::size_t naux = ref.naux;
  if (naux == 0) return;
  const bool has_w = !bar_w_metric.empty();
  const bool has_p = !bar_p_proj.empty();
  const bool has_j = !bar_j_kept.empty();
  if (!has_w && !has_p && !has_j) return;

  std::vector<bool> is_kept(naux, false);
  for (std::size_t k : ref.j_kept) is_kept[k] = true;

  auto apply_sym_spectral = [&](const std::vector<double>& bar_f, auto factor_fn) {
    std::vector<double> b_sym(naux * naux, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        b_sym[p * naux + q] = 0.5 * (bar_f[p * naux + q] + bar_f[q * naux + p]);
      }
    }
    std::vector<double> tmp(naux * naux, 0.0), g(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'N', naux, naux, naux, b_sym.data(), ref.j_eig.vectors.data(), tmp.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', naux, naux, naux, ref.j_eig.vectors.data(), tmp.data(), g.data(),
                     1.0, 0.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        g[p * naux + q] *= factor_fn(p, q);
      }
    }
    tensor::cpu_gemm('N', 'N', naux, naux, naux, ref.j_eig.vectors.data(), g.data(), tmp.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', naux, naux, naux, tmp.data(), ref.j_eig.vectors.data(),
                     bar_j_ao_extra.data(), 1.0, 1.0, plan);
    flops_acc += 8 * naux * naux * naux;
  };

  if (has_w) {
    apply_sym_spectral(bar_w_metric, [&](std::size_t p, std::size_t q) {
      const double lp = ref.j_eig.values[p];
      const double lq = ref.j_eig.values[q];
      if (is_kept[p] && is_kept[q]) {
        const double sp = std::sqrt(lp);
        const double sq = std::sqrt(lq);
        return -1.0 / (sp * sq * (sp + sq));
      }
      if (is_kept[p] && !is_kept[q]) return (1.0 / std::sqrt(lp)) / (lp - lq);
      if (!is_kept[p] && is_kept[q]) return (1.0 / std::sqrt(lq)) / (lq - lp);
      return 0.0;
    });
  }
  if (has_p) {
    apply_sym_spectral(bar_p_proj, [&](std::size_t p, std::size_t q) {
      const double lp = ref.j_eig.values[p];
      const double lq = ref.j_eig.values[q];
      if (is_kept[p] && !is_kept[q]) return 1.0 / (lp - lq);
      if (!is_kept[p] && is_kept[q]) return 1.0 / (lq - lp);
      return 0.0;
    });
  }
  if (has_j) {
    apply_sym_spectral(bar_j_kept, [&](std::size_t p, std::size_t q) {
      const double lp = ref.j_eig.values[p];
      const double lq = ref.j_eig.values[q];
      if (is_kept[p] && is_kept[q]) return 1.0;
      if (is_kept[p] && !is_kept[q]) return lp / (lp - lq);
      if (!is_kept[p] && is_kept[q]) return lq / (lq - lp);
      return 0.0;
    });
  }
}

}  // namespace

/** Exact reverse-mode pullback of build_local_fit_factor given cotangent bar_l_fit [m, m].
 *  Handles use_ref_w_metric, full-rank Cholesky, full-rank spectral, and truncated-metric branches.
 */
void pullback_local_fit_factor(
    const LocalFitFactor& fit, std::size_t naux, const std::vector<double>& bar_l_fit,
    std::vector<double>& bar_j_ao_extra, std::vector<double>& bar_w_metric_extra,
    std::vector<double>& bar_p_proj_extra, std::vector<double>& bar_j_kept_extra,
    std::vector<double>& bar_w_act_out, const tensor::CpuLinalgPlan& plan, std::size_t& flops_acc) {
  const std::size_t m = fit.active_aux.size();
  bar_w_act_out.assign(m, 0.0);
  if (m == 0 || fit.use_global_df) return;

  if (fit.use_ref_w_metric) {
    if (bar_w_metric_extra.empty()) bar_w_metric_extra.assign(naux * naux, 0.0);
    for (std::size_t k = 0; k < naux * naux; ++k) bar_w_metric_extra[k] += bar_l_fit[k];
    return;
  }
  if (!fit.has_reverse_cache) {
    throw std::logic_error("SparseDlpno reverse: missing LocalFitFactor reverse cache");
  }

  // Helper: reverse lower Cholesky solve L * Y = RHS given bar_Y -> (bar_RHS, symmetric bar_M)
  // where M = L L^T.
  auto reverse_cholesky_trsm = [&](const std::vector<double>& chol_l, const std::vector<double>& y,
                                   const std::vector<double>& bar_y, std::vector<double>& bar_rhs,
                                   std::vector<double>& bar_m) {
    // bar_RHS = L^{-T} bar_Y
    bar_rhs = bar_y;
    tensor::cpu_trsm('L', 'L', 'T', 'N', m, m, chol_l.data(), bar_rhs.data(), 1.0, plan);
    // bar_L = -bar_RHS * Y^T
    std::vector<double> bar_l(m * m, 0.0);
    tensor::cpu_gemm('N', 'T', m, m, m, bar_rhs.data(), y.data(), bar_l.data(), -1.0, 0.0, plan);
    // X = L^T * bar_L (only lower triangle of L matters -> zero upper triangle of bar_L first)
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = a + 1; b < m; ++b) bar_l[a * m + b] = 0.0;
    }
    std::vector<double> x_mat(m * m, 0.0);
    // Lower-triangular L^T * bar_L:
    std::vector<double> l_low = chol_l;
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = a + 1; b < m; ++b) l_low[a * m + b] = 0.0;
    }
    tensor::cpu_gemm('T', 'N', m, m, m, l_low.data(), bar_l.data(), x_mat.data(), 1.0, 0.0, plan);
    std::vector<double> s_mat(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      s_mat[a * m + a] = 0.5 * x_mat[a * m + a];
      for (std::size_t b = 0; b < a; ++b) {
        const double v = 0.5 * x_mat[a * m + b];
        s_mat[a * m + b] = v;
        s_mat[b * m + a] = v;
      }
    }
    // bar_M = L^{-T} * S * L^{-1}: solve L^T * tmp = S, then L^T * bar_M = tmp^T -> symmetrize.
    tensor::cpu_trsm('L', 'L', 'T', 'N', m, m, chol_l.data(), s_mat.data(), 1.0, plan);
    std::vector<double> s_t(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) s_t[a * m + b] = s_mat[b * m + a];
    }
    tensor::cpu_trsm('L', 'L', 'T', 'N', m, m, chol_l.data(), s_t.data(), 1.0, plan);
    bar_m.assign(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) {
        bar_m[a * m + b] = 0.5 * (s_t[a * m + b] + s_t[b * m + a]);
      }
    }
    flops_acc += 6 * m * m * m;
  };

  if (!fit.is_truncated) {
    std::vector<double> bar_m(m * m, 0.0);
    if (fit.used_cholesky) {
      std::vector<double> bar_rhs;
      reverse_cholesky_trsm(fit.chol_l, fit.l_fit, bar_l_fit, bar_rhs, bar_m);
      for (std::size_t a = 0; a < m; ++a) bar_w_act_out[a] += bar_rhs[a * m + a];
    } else {
      // l_fit[k, a] = lam_k^{-1/2} V[a, k] w_a (for lam_k > cut)
      const auto& eig = fit.h_or_m_eig;
      std::vector<double> bar_v(m * m, 0.0), bar_lam(m, 0.0);
      for (std::size_t k = 0; k < m; ++k) {
        if (eig.values[k] <= fit.spectral_cut) continue;
        const double inv_s = 1.0 / std::sqrt(eig.values[k]);
        const double inv_s3 = inv_s / eig.values[k];
        for (std::size_t a = 0; a < m; ++a) {
          const double by = bar_l_fit[k * m + a];
          const double vak = eig.vectors[a * m + k];
          bar_w_act_out[a] += by * inv_s * vak;
          bar_v[a * m + k] += by * inv_s * fit.w_act[a];
          bar_lam[k] += -0.5 * inv_s3 * by * vak * fit.w_act[a];
        }
      }
      bar_m = sym_eigen_vjp(eig, bar_v, bar_lam, m, plan, flops_acc);
    }

    for (std::size_t a = 0; a < m; ++a) {
      const std::size_t pa = fit.active_aux[a];
      double bm_wj = 0.0;
      for (std::size_t b = 0; b < m; ++b) {
        const std::size_t pb = fit.active_aux[b];
        const double bm = bar_m[a * m + b];
        bar_j_ao_extra[pa * naux + pb] += fit.w_act[a] * bm * fit.w_act[b];
        bm_wj += bm * fit.w_act[b] * fit.j_act[a * m + b];
      }
      bar_w_act_out[a] += 2.0 * bm_wj - 2.0 * fit.gamma * fit.w_act[a] * bar_m[a * m + a];
    }
    return;
  }

  // Truncated global metric branch:
  //   H = G^{1/2} W J_kept W G^{1/2} + gamma ((I - G) + G^{1/2} diag(1 - w^2) G^{1/2})
  //   L_fit = L^{-1} (G^{1/2} W)  [or H^{-1/2} (G^{1/2} W)].
  std::vector<double> bar_gw(m * m, 0.0), bar_h(m * m, 0.0);
  if (fit.used_cholesky) {
    reverse_cholesky_trsm(fit.chol_l, fit.l_fit, bar_l_fit, bar_gw, bar_h);
  } else {
    const auto& eig = fit.h_or_m_eig;
    std::vector<double> hs(m * m, 0.0), gw(m * m, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
      if (eig.values[k] <= fit.spectral_cut) continue;
      const double inv_s = 1.0 / std::sqrt(eig.values[k]);
      for (std::size_t row = 0; row < m; ++row) hs[k * m + row] = inv_s * eig.vectors[row * m + k];
    }
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) gw[a * m + b] = fit.g_sqrt[a * m + b] * fit.w_act[b];
    }
    tensor::cpu_gemm('T', 'N', m, m, m, hs.data(), bar_l_fit.data(), bar_gw.data(), 1.0, 0.0, plan);
    std::vector<double> bar_hs(m * m, 0.0);
    tensor::cpu_gemm('N', 'T', m, m, m, bar_l_fit.data(), gw.data(), bar_hs.data(), 1.0, 0.0, plan);
    std::vector<double> bar_v(m * m, 0.0), bar_lam(m, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
      if (eig.values[k] <= fit.spectral_cut) continue;
      const double inv_s = 1.0 / std::sqrt(eig.values[k]);
      const double inv_s3 = inv_s / eig.values[k];
      for (std::size_t row = 0; row < m; ++row) {
        const double bhs = bar_hs[k * m + row];
        bar_v[row * m + k] += bhs * inv_s;
        bar_lam[k] += -0.5 * inv_s3 * bhs * eig.vectors[row * m + k];
      }
    }
    bar_h = sym_eigen_vjp(eig, bar_v, bar_lam, m, plan, flops_acc);
    flops_acc += 4 * m * m * m;
  }

  // Pull back gw = g_sqrt * diag(w_act) -> bar_g_sqrt, bar_w_act.
  std::vector<double> bar_g_sqrt(m * m, 0.0), bar_g_sub(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      bar_g_sqrt[a * m + b] += bar_gw[a * m + b] * fit.w_act[b];
      bar_w_act_out[b] += bar_gw[a * m + b] * fit.g_sqrt[a * m + b];
    }
  }
  // Pull back H = g_sqrt * wjw * g_sqrt + gamma * (I - g_sub + g_sqrt * diag(1 - w^2) * g_sqrt).
  std::vector<double> wjw(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      wjw[a * m + b] = fit.w_act[a] * fit.j_act[a * m + b] * fit.w_act[b];
    }
    wjw[a * m + a] += fit.gamma * (1.0 - fit.w_act[a] * fit.w_act[a]);
  }
  for (std::size_t k = 0; k < m * m; ++k) bar_g_sub[k] -= fit.gamma * bar_h[k];

  std::vector<double> bh_gs(m * m, 0.0), bar_wjw(m * m, 0.0);
  tensor::cpu_gemm('N', 'N', m, m, m, bar_h.data(), fit.g_sqrt.data(), bh_gs.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', m, m, m, fit.g_sqrt.data(), bh_gs.data(), bar_wjw.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', m, m, m, bh_gs.data(), wjw.data(), bar_g_sqrt.data(), 2.0, 1.0, plan);
  flops_acc += 6 * m * m * m;

  if (bar_j_kept_extra.empty()) bar_j_kept_extra.assign(naux * naux, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = fit.active_aux[a];
    double acc = 0.0;
    for (std::size_t b = 0; b < m; ++b) {
      const std::size_t pb = fit.active_aux[b];
      const double bw = 0.5 * (bar_wjw[a * m + b] + bar_wjw[b * m + a]);
      bar_j_kept_extra[pa * naux + pb] += fit.w_act[a] * bw * fit.w_act[b];
      acc += bw * fit.w_act[b] * fit.j_act[a * m + b];
    }
    bar_w_act_out[a] += 2.0 * acc - 2.0 * fit.gamma * fit.w_act[a] * bar_wjw[a * m + a];
  }

  // Pull back g_sqrt = g_eig.vectors * diag(sqrt(lam)) * g_eig.vectors^T -> bar_g_sub.
  std::vector<double> bgs_sym(m * m, 0.0), tmp_g(m * m, 0.0), g_f(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      bgs_sym[a * m + b] = 0.5 * (bar_g_sqrt[a * m + b] + bar_g_sqrt[b * m + a]);
    }
  }
  tensor::cpu_gemm('N', 'N', m, m, m, bgs_sym.data(), fit.g_eig.vectors.data(), tmp_g.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', m, m, m, fit.g_eig.vectors.data(), tmp_g.data(), g_f.data(), 1.0, 0.0,
                   plan);
  for (std::size_t a = 0; a < m; ++a) {
    const double sa = (fit.g_eig.values[a] > 0.0) ? std::sqrt(fit.g_eig.values[a]) : 0.0;
    for (std::size_t b = 0; b < m; ++b) {
      const double sb = (fit.g_eig.values[b] > 0.0) ? std::sqrt(fit.g_eig.values[b]) : 0.0;
      const double den = sa + sb;
      g_f[a * m + b] = (den > 1.0e-14) ? (g_f[a * m + b] / den) : 0.0;
    }
  }
  tensor::cpu_gemm('N', 'N', m, m, m, fit.g_eig.vectors.data(), g_f.data(), tmp_g.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', m, m, m, tmp_g.data(), fit.g_eig.vectors.data(), bar_g_sub.data(), 1.0,
                   1.0, plan);
  flops_acc += 8 * m * m * m;

  if (bar_p_proj_extra.empty()) bar_p_proj_extra.assign(naux * naux, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = fit.active_aux[a];
    for (std::size_t b = 0; b < m; ++b) {
      const std::size_t pb = fit.active_aux[b];
      bar_p_proj_extra[pa * naux + pb] += bar_g_sub[a * m + b];
    }
  }
}

namespace {

/** Exact reverse-mode pullback of build_compressed_pao_basis. */
void pullback_compressed_pao_basis(
    const SparsePaoReverseCache& rev, const std::vector<double>& eps_vir,
    const std::vector<double>& u_v, std::size_t n_vir, const std::vector<double>& bar_p_pao,
    const std::vector<double>& bar_p_pao_eff, const std::vector<double>& bar_eps_pao,
    std::vector<double>& bar_eps_vir, std::vector<double>& bar_u_v,
    std::vector<double>& bar_w_pao_ij, const tensor::CpuLinalgPlan& plan, std::size_t& flops_acc) {
  const std::size_t d = rev.d_pao;
  if (d == 0) return;
  if (rev.all_unit) {
    for (std::size_t a = 0; a < n_vir; ++a) bar_eps_vir[a] += bar_eps_pao[a];
    return;
  }

  // Step 1: Reverse semicanonicalization P_p = P_raw * V_f, P_p_eff = P_raw_att * V_f, and
  //   F_pao = P_raw_att^T diag(eps_vir) P_raw_att + diag((1 - s_pao^2) * kSmoothExitFockShift).
  std::vector<double> bar_p_raw(n_vir * d, 0.0);
  std::vector<double> bar_vf(d * d, 0.0);
  std::vector<double> bar_s(d, 0.0);
  if (rev.use_spectral_attenuation) {
    std::vector<double> bar_p_raw_att(n_vir * d, 0.0);
    tensor::cpu_gemm('N', 'T', n_vir, d, d, bar_p_pao.data(), rev.f_eig.vectors.data(),
                     bar_p_raw.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_vir, d, d, bar_p_pao_eff.data(), rev.f_eig.vectors.data(),
                     bar_p_raw_att.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', d, d, n_vir, rev.p_raw.data(), bar_p_pao.data(), bar_vf.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', d, d, n_vir, rev.p_raw_att.data(), bar_p_pao_eff.data(),
                     bar_vf.data(), 1.0, 1.0, plan);
    flops_acc += 8 * n_vir * d * d;

    const auto bar_f_pao = sym_eigen_vjp(rev.f_eig, bar_vf, bar_eps_pao, d, plan, flops_acc);

    std::vector<double> pa_bf(n_vir * d, 0.0);
    tensor::cpu_gemm('N', 'N', n_vir, d, d, rev.p_raw_att.data(), bar_f_pao.data(), pa_bf.data(),
                     1.0, 0.0, plan);
    flops_acc += 2 * n_vir * d * d;
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double ea = eps_vir[a];
      double be = 0.0;
      for (std::size_t col = 0; col < d; ++col) {
        bar_p_raw_att[a * d + col] += 2.0 * ea * pa_bf[a * d + col];
        be += rev.p_raw_att[a * d + col] * pa_bf[a * d + col];
      }
      bar_eps_vir[a] += be;
    }
    for (std::size_t col = 0; col < d; ++col) {
      const double sk = rev.s_pao[col];
      bar_s[col] += -2.0 * kSmoothExitFockShift * sk * bar_f_pao[col * d + col];
      double dot_p = 0.0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double bpa = bar_p_raw_att[a * d + col];
        bar_p_raw[a * d + col] += sk * bpa;
        dot_p += rev.p_raw[a * d + col] * bpa;
      }
      bar_s[col] += dot_p;
    }
  } else {
    std::vector<double> bar_p_tot(n_vir * d, 0.0);
    for (std::size_t idx = 0; idx < n_vir * d; ++idx) {
      bar_p_tot[idx] = bar_p_pao[idx] + bar_p_pao_eff[idx];
    }
    tensor::cpu_gemm('N', 'T', n_vir, d, d, bar_p_tot.data(), rev.f_eig.vectors.data(),
                     bar_p_raw.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', d, d, n_vir, rev.p_raw.data(), bar_p_tot.data(), bar_vf.data(), 1.0,
                     0.0, plan);
    flops_acc += 4 * n_vir * d * d;

    const auto bar_f_pao = sym_eigen_vjp(rev.f_eig, bar_vf, bar_eps_pao, d, plan, flops_acc);

    std::vector<double> p_bf(n_vir * d, 0.0);
    tensor::cpu_gemm('N', 'N', n_vir, d, d, rev.p_raw.data(), bar_f_pao.data(), p_bf.data(), 1.0,
                     0.0, plan);
    flops_acc += 2 * n_vir * d * d;
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double ea = eps_vir[a];
      double be = 0.0;
      for (std::size_t col = 0; col < d; ++col) {
        bar_p_raw[a * d + col] += 2.0 * ea * p_bf[a * d + col];
        be += rev.p_raw[a * d + col] * p_bf[a * d + col];
      }
      bar_eps_vir[a] += be;
    }
  }

  // Step 2: Reverse P_raw and s_pao from X [m_ao, n_vir] = diag(sqrt(w_act)) * U_v[act_ao, :].
  const std::size_t m_ao = rev.act_ao.size();
  std::vector<double> bar_x(m_ao * n_vir, 0.0);
  if (rev.used_compact_gram) {
    // P_raw = X^T * Z_scaled, Z_scaled[:, col] = Z[:, k] / sqrt(lam[k]), G = X X^T.
    const auto& eig = rev.gram_or_a_eig;
    std::vector<double> z_scaled(m_ao * d, 0.0);
    for (std::size_t col = 0; col < d; ++col) {
      const std::size_t k = rev.kept_pao[col];
      const double inv_s = 1.0 / std::sqrt(eig.values[k]);
      for (std::size_t r = 0; r < m_ao; ++r) {
        z_scaled[r * d + col] = eig.vectors[r * m_ao + k] * inv_s;
      }
    }
    tensor::cpu_gemm('N', 'T', m_ao, n_vir, d, z_scaled.data(), bar_p_raw.data(), bar_x.data(), 1.0,
                     0.0, plan);
    std::vector<double> bar_z_scaled(m_ao * d, 0.0);
    tensor::cpu_gemm('N', 'N', m_ao, d, n_vir, rev.x_mat.data(), bar_p_raw.data(),
                     bar_z_scaled.data(), 1.0, 0.0, plan);
    flops_acc += 4 * m_ao * n_vir * d;

    std::vector<double> bar_z(m_ao * m_ao, 0.0), bar_lam(m_ao, 0.0);
    for (std::size_t col = 0; col < d; ++col) {
      const std::size_t k = rev.kept_pao[col];
      const double inv_s = 1.0 / std::sqrt(eig.values[k]);
      const double inv_s3 = inv_s / eig.values[k];
      double dot_z = 0.0;
      for (std::size_t r = 0; r < m_ao; ++r) {
        bar_z[r * m_ao + k] += bar_z_scaled[r * d + col] * inv_s;
        dot_z += eig.vectors[r * m_ao + k] * bar_z_scaled[r * d + col];
      }
      bar_lam[k] += -0.5 * inv_s3 * dot_z;
      if (rev.use_spectral_attenuation && bar_s[col] != 0.0) {
        bar_lam[k] +=
            bar_s[col] * quintic_smoothstep_deriv(eig.values[k], rev.spec_lo, rev.spec_hi);
      }
    }
    const auto bar_g = sym_eigen_vjp(eig, bar_z, bar_lam, m_ao, plan, flops_acc);
    tensor::cpu_gemm('N', 'N', m_ao, n_vir, m_ao, bar_g.data(), rev.x_mat.data(), bar_x.data(), 2.0,
                     1.0, plan);
    flops_acc += 2 * m_ao * m_ao * n_vir;
  } else {
    // P_raw = V_a[:, kept], A = X^T X.
    const auto& eig = rev.gram_or_a_eig;
    std::vector<double> bar_va(n_vir * n_vir, 0.0), bar_lam(n_vir, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t col = 0; col < d; ++col) {
        bar_va[a * n_vir + rev.kept_pao[col]] += bar_p_raw[a * d + col];
      }
    }
    if (rev.use_spectral_attenuation) {
      for (std::size_t col = 0; col < d; ++col) {
        if (bar_s[col] != 0.0) {
          const std::size_t k = rev.kept_pao[col];
          bar_lam[k] +=
              bar_s[col] * quintic_smoothstep_deriv(eig.values[k], rev.spec_lo, rev.spec_hi);
        }
      }
    }
    const auto bar_a = sym_eigen_vjp(eig, bar_va, bar_lam, n_vir, plan, flops_acc);
    tensor::cpu_gemm('N', 'N', m_ao, n_vir, n_vir, rev.x_mat.data(), bar_a.data(), bar_x.data(),
                     2.0, 0.0, plan);
    flops_acc += 2 * m_ao * n_vir * n_vir;
  }

  // Step 3: Reverse X[r, a] = sqrt(w_act[r]) * U_v[mu, a].
  for (std::size_t r = 0; r < m_ao; ++r) {
    const std::size_t mu = rev.act_ao[r];
    const double sw = std::sqrt(rev.w_act[r]);
    const double inv_2sw = (sw > 0.0) ? (0.5 / sw) : 0.0;
    double dot_u = 0.0;
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double bx = bar_x[r * n_vir + a];
      bar_u_v[mu * n_vir + a] += sw * bx;
      dot_u += bx * u_v[mu * n_vir + a];
    }
    bar_w_pao_ij[mu] += inv_2sw * dot_u;
  }
}

/** Exact reverse-mode pullback of local 3-center projection:
 *    eov[q, c] = sum_{mu, nu} L_occ[nu, occ] * (mu nu | active_aux[q]) * C_basis[mu, c]. */
void pullback_local_3c_ov(const SmoothDfRhfRef& ref, const std::vector<double>& l_occ,
                          std::size_t n_occ, const std::vector<double>& c_basis,
                          const std::vector<std::size_t>& active_aux, std::size_t occ_idx,
                          std::size_t n_col, const std::vector<double>& bar_eov,
                          std::vector<double>& bar_l_occ, std::vector<double>& bar_c_basis,
                          std::vector<double>& bar_3c_ao_extra, const tensor::CpuLinalgPlan& plan,
                          std::size_t& flops_acc) {
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t m = active_aux.size();
  if (m == 0 || n_col == 0) return;

  std::vector<double> l_col(nbf, 0.0);
  for (std::size_t nu = 0; nu < nbf; ++nu) l_col[nu] = l_occ[nu * n_occ + occ_idx];

  std::vector<double> ao_slice(nbf * nbf, 0.0);
  std::vector<double> v_mu(nbf, 0.0), h_mu(nbf, 0.0), h_nu(nbf, 0.0);
  for (std::size_t q = 0; q < m; ++q) {
    const std::size_t s = active_aux[q];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
      }
    }
    // v_mu[mu] = sum_c c_basis[mu, c] * bar_eov[q, c]
    tensor::cpu_gemv('N', nbf, n_col, c_basis.data(), bar_eov.data() + q * n_col, v_mu.data(), 1.0,
                     0.0, plan);
    // h_mu = ao_slice * l_col, h_nu = ao_slice * v_mu (ao_slice symmetric)
    tensor::cpu_gemv('N', nbf, nbf, ao_slice.data(), l_col.data(), h_mu.data(), 1.0, 0.0, plan);
    tensor::cpu_gemv('N', nbf, nbf, ao_slice.data(), v_mu.data(), h_nu.data(), 1.0, 0.0, plan);
    for (std::size_t nu = 0; nu < nbf; ++nu) bar_l_occ[nu * n_occ + occ_idx] += h_nu[nu];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const double hm = h_mu[mu];
      const double* be = bar_eov.data() + q * n_col;
      double* bc = bar_c_basis.data() + mu * n_col;
      for (std::size_t c = 0; c < n_col; ++c) bc[c] += hm * be[c];
      const double vm = v_mu[mu];
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        bar_3c_ao_extra[(mu * nbf + nu) * naux + s] += vm * l_col[nu];
      }
    }
    flops_acc += 2 * (nbf * n_col + 2 * nbf * nbf + nbf * n_col + nbf * nbf);
  }
}

/** Exact reverse-mode pullback of local 3-center VV block:
 *    raw_vv[q, a, b] = sum_{mu, nu} C_a[mu, a] * (mu nu | active_aux[q]) * C_b[nu, b]. */
void pullback_local_3c_vv(const SmoothDfRhfRef& ref, const std::vector<double>& c_a,
                          std::size_t n_a, const std::vector<double>& c_b, std::size_t n_b,
                          const std::vector<std::size_t>& active_aux,
                          const std::vector<double>& bar_raw_vv, std::vector<double>& bar_c_a,
                          std::vector<double>& bar_c_b, std::vector<double>& bar_3c_ao_extra,
                          const tensor::CpuLinalgPlan& plan, std::size_t& flops_acc) {
  const std::size_t nbf = ref.nbf;
  const std::size_t naux = ref.naux;
  const std::size_t m = active_aux.size();
  if (m == 0 || n_a == 0 || n_b == 0) return;

  std::vector<double> ao_slice(nbf * nbf, 0.0);
  std::vector<double> ao_cb(nbf * n_b, 0.0), ao_ca(nbf * n_a, 0.0);
  std::vector<double> ca_bar(nbf * n_b, 0.0), bar_ao(nbf * nbf, 0.0);
  for (std::size_t q = 0; q < m; ++q) {
    const std::size_t s = active_aux[q];
    const double* br = bar_raw_vv.data() + q * n_a * n_b;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, n_b, nbf, ao_slice.data(), c_b.data(), ao_cb.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', nbf, n_a, n_b, ao_cb.data(), br, bar_c_a.data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_a, nbf, ao_slice.data(), c_a.data(), ao_ca.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'N', nbf, n_b, n_a, ao_ca.data(), br, bar_c_b.data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_b, n_a, c_a.data(), br, ca_bar.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_b, ca_bar.data(), c_b.data(), bar_ao.data(), 1.0, 0.0,
                     plan);
    for (std::size_t mn = 0; mn < nbf * nbf; ++mn) {
      bar_3c_ao_extra[mn * naux + s] += bar_ao[mn];
    }
    flops_acc += 2 * (nbf * nbf * (n_a + n_b) + 3 * nbf * n_a * n_b + nbf * nbf * n_b);
  }
}

/** Pull back accumulated orbital, DF, PAO, local-fit, and spatial cotangents through
 *  Pipek-Mezey CPL and RHF CPHF to obtain dE/dR [3 * n_atoms]. */
std::vector<double> assemble_sparse_nuclear_gradient(const SparseReverseState& st,
                                                     const SparseDlpnoOptions& options,
                                                     SparseOrbitalDomainCotangents& cot,
                                                     double& cpl_res_out, std::size_t& flops_acc) {
  const auto& ref = *st.ref;
  const auto& plan = options.linalg_plan;
  const std::size_t nbf = st.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_mo = st.n_mo;
  const std::size_t n_mo_full = st.n_mo_full;
  const std::size_t n_frz = st.n_frz;
  const std::size_t n_occ_tot = ref.n_occ;
  const std::size_t naux = st.naux;
  const std::size_t n_atoms = st.n_atoms;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  std::vector<double> bar_u(oo, 0.0);
  std::vector<double> bar_eps(n_mo_full, 0.0);
  std::vector<double> bar_c_obs(nbf * n_mo_full, 0.0);
  std::vector<double> bar_s_ao(nbf_sq, 0.0);

  // 1. Pull back bar_b_oo, bar_b_ov, bar_b_vv -> bar_b_can and bar_u.
  std::vector<double> bar_b_can;
  if (st.need_global_b_mo) {
    bar_b_can.assign(naux * n_mo_full * n_mo_full, 0.0);
    std::vector<double> bo_can(oo, 0.0), bov_can(ov, 0.0);
    std::vector<double> tmp_oo(oo, 0.0), bar_bo_can(oo, 0.0), bar_bov_can(ov, 0.0);
    const bool has_oo_vv = !cot.bar_b_oo.empty();
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = ref.b_can.data() + p * n_mo_full * n_mo_full;
      double* bbc = bar_b_can.data() + p * n_mo_full * n_mo_full;
      const double* bbov = cot.bar_b_ov.data() + p * ov;
      if (st.do_localize) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            bov_can[i * n_vir + a] = bp[(n_frz + i) * n_mo_full + (n_occ_tot + a)];
          }
        }
        // b_ov = U^T bov_can -> bar_u += bov_can * bbov^T, bar_bov_can = U * bbov.
        tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, bov_can.data(), bbov, bar_u.data(), 1.0,
                         1.0, plan);
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, st.u_loc->data(), bbov, bar_bov_can.data(),
                         1.0, 0.0, plan);
        flops_acc += 4 * ov * n_occ;
      } else {
        std::copy_n(bbov, ov, bar_bov_can.data());
      }
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          bbc[(n_frz + i) * n_mo_full + (n_occ_tot + a)] += bar_bov_can[i * n_vir + a];
        }
      }
      if (has_oo_vv) {
        const double* bboo = cot.bar_b_oo.data() + p * oo;
        if (st.do_localize) {
          for (std::size_t i = 0; i < n_occ; ++i) {
            for (std::size_t j = 0; j < n_occ; ++j) {
              bo_can[i * n_occ + j] = bp[(n_frz + i) * n_mo_full + (n_frz + j)];
            }
          }
          // b_oo = U^T bo_can U
          tensor::cpu_gemm('N', 'N', n_occ, n_occ, n_occ, bo_can.data(), st.u_loc->data(),
                           tmp_oo.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ, tmp_oo.data(), bboo, bar_u.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_occ, bo_can.data(), st.u_loc->data(),
                           tmp_oo.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_occ, n_occ, n_occ, tmp_oo.data(), bboo, bar_u.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'N', n_occ, n_occ, n_occ, st.u_loc->data(), bboo, tmp_oo.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ, tmp_oo.data(), st.u_loc->data(),
                           bar_bo_can.data(), 1.0, 0.0, plan);
          flops_acc += 12 * oo * n_occ;
        } else {
          std::copy_n(bboo, oo, bar_bo_can.data());
        }
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            bbc[(n_frz + i) * n_mo_full + (n_frz + j)] += bar_bo_can[i * n_occ + j];
          }
        }
        const double* bbvv = cot.bar_b_vv.data() + p * vv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bbc[(n_occ_tot + a) * n_mo_full + (n_occ_tot + b)] += bbvv[a * n_vir + b];
          }
        }
      }
    }
  }

  // 2. Pull back bar_f_loc and bar_eps_vir -> bar_eps and bar_u.
  for (std::size_t a = 0; a < n_vir; ++a) {
    bar_eps[n_occ_tot + a] += cot.bar_eps_vir[a] + cot.bar_f_loc[(n_occ + a) * n_mo + (n_occ + a)];
  }
  for (std::size_t m = 0; m < n_occ; ++m) {
    const double em = ref.eps[n_frz + m];
    double bem = 0.0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double umi = (*st.u_loc)[m * n_occ + i];
      double sum_j = 0.0;
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double f_sym = 0.5 * (cot.bar_f_loc[i * n_mo + j] + cot.bar_f_loc[j * n_mo + i]);
        sum_j += f_sym * (*st.u_loc)[m * n_occ + j];
      }
      bem += umi * sum_j;
      bar_u[m * n_occ + i] += 2.0 * em * sum_j;
    }
    bar_eps[n_frz + m] += bem;
  }

  // 3. Pull back bar_c_vir -> bar_c_obs[:, n_occ_tot:].
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      bar_c_obs[mu * n_mo_full + (n_occ_tot + a)] += cot.bar_c_vir[mu * n_vir + a];
    }
  }

  // 4. Pull back bar_u_v through U_v = S^{1/2} C_vir -> bar_c_obs[:, n_occ_tot:] and bar_s_ao.
  if (options.enable_pao_domain) {
    double max_buv = 0.0;
    for (double v : cot.bar_u_v) max_buv = std::max(max_buv, std::abs(v));
    if (max_buv > 0.0) {
      std::vector<double> bar_cv_uv(nbf * n_vir, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, st.s_half->data(), cot.bar_u_v.data(),
                       bar_cv_uv.data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          bar_c_obs[mu * n_mo_full + (n_occ_tot + a)] += bar_cv_uv[mu * n_vir + a];
        }
      }
      std::vector<double> bar_sh(nbf_sq, 0.0), bar_sh_sym(nbf_sq, 0.0);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, cot.bar_u_v.data(), st.c_vir->data(),
                       bar_sh.data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          bar_sh_sym[mu * nbf + nu] = 0.5 * (bar_sh[mu * nbf + nu] + bar_sh[nu * nbf + mu]);
        }
      }
      std::vector<double> tmp_s(nbf_sq, 0.0), g_s(nbf_sq, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bar_sh_sym.data(), ref.s_eig.vectors.data(),
                       tmp_s.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, ref.s_eig.vectors.data(), tmp_s.data(), g_s.data(),
                       1.0, 0.0, plan);
      for (std::size_t p = 0; p < nbf; ++p) {
        const double sp = ref.s_eig.values[p] > 1.0e-14 ? std::sqrt(ref.s_eig.values[p]) : 0.0;
        for (std::size_t q = 0; q < nbf; ++q) {
          const double sq = ref.s_eig.values[q] > 1.0e-14 ? std::sqrt(ref.s_eig.values[q]) : 0.0;
          const double denom = sp + sq;
          g_s[p * nbf + q] = (denom > 1.0e-14) ? (g_s[p * nbf + q] / denom) : 0.0;
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.s_eig.vectors.data(), g_s.data(), tmp_s.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, tmp_s.data(), ref.s_eig.vectors.data(),
                       bar_s_ao.data(), 1.0, 1.0, plan);
      flops_acc += 2 * nbf_sq * n_vir + 10 * nbf_sq * nbf;
    }
  }

  // 5. Pull back global spectral metric extras (W_metric, P_proj, J_kept) -> bar_j_ao_extra.
  pullback_global_metric_spectral(ref, cot.bar_w_metric_extra, cot.bar_p_proj_extra,
                                  cot.bar_j_kept_extra, cot.bar_j_ao_extra, plan, flops_acc);

  // 6. Pull back (bar_w_pao_i, bar_w_fit_atom, bar_w_pair, bar_d_atom_extra) -> bar_d_atom
  //    -> bar_sl -> (bar_s_ao, bar_l_occ).
  std::vector<double> bar_d_atom = cot.bar_d_atom_extra;
  if (options.enable_pao_domain) {
    std::vector<double> bar_w_pao_atom(n_occ * n_atoms, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const std::size_t atom = static_cast<std::size_t>((*st.ao_atoms)[mu]);
        bar_w_pao_atom[i * n_atoms + atom] += cot.bar_w_pao_i[i * nbf + mu];
      }
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        bar_d_atom[i * n_atoms + atom] += bar_w_pao_atom[i * n_atoms + atom] *
                                          quintic_smoothstep_deriv((*st.d_atom)[i * n_atoms + atom],
                                                                   options.pao_lo, options.pao_hi);
      }
    }
  }
  if (options.enable_local_fitting) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        bar_d_atom[i * n_atoms + atom] += cot.bar_w_fit_atom[i * n_atoms + atom] *
                                          quintic_smoothstep_deriv((*st.d_atom)[i * n_atoms + atom],
                                                                   options.fit_lo, options.fit_hi);
      }
    }
  }
  if (options.enable_pair_screening) {
    const auto& pairs = *st.pairs;
    for (std::size_t pid = 0; pid < pairs.size(); ++pid) {
      const auto& sp = pairs[pid];
      const double bs = cot.bar_w_pair[pid] *
                        quintic_smoothstep_deriv(sp.s_pair, options.pair_lo, options.pair_hi);
      if (bs == 0.0) continue;
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        bar_d_atom[sp.i * n_atoms + atom] += bs * (*st.d_atom)[sp.j * n_atoms + atom];
        bar_d_atom[sp.j * n_atoms + atom] += bs * (*st.d_atom)[sp.i * n_atoms + atom];
      }
    }
  }

  std::vector<double> bar_sl(nbf * n_occ, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const std::size_t atom = static_cast<std::size_t>((*st.ao_atoms)[mu]);
    for (std::size_t i = 0; i < n_occ; ++i) {
      bar_sl[mu * n_occ + i] = 2.0 * (*st.sl)[mu * n_occ + i] * bar_d_atom[i * n_atoms + atom];
    }
  }
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, bar_sl.data(), st.l_occ->data(), bar_s_ao.data(), 1.0,
                   1.0, plan);
  tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ref.one_e.overlap.data(), bar_sl.data(),
                   cot.bar_l_occ.data(), 1.0, 1.0, plan);
  flops_acc += 4 * nbf_sq * n_occ;

  // 7. Pull back bar_l_occ through L = C_occ_can * U_loc -> bar_c_obs[:, n_frz:n_occ_tot] & bar_u.
  {
    std::vector<double> bar_co_l(nbf * n_occ, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, n_occ, n_occ, cot.bar_l_occ.data(), st.u_loc->data(),
                     bar_co_l.data(), 1.0, 0.0, plan);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        bar_c_obs[mu * n_mo_full + (n_frz + i)] += bar_co_l[mu * n_occ + i];
      }
    }
    tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, st.c_occ_can->data(), cot.bar_l_occ.data(),
                     bar_u.data(), 1.0, 1.0, plan);
    flops_acc += 4 * nbf * oo;
  }

  cpl_res_out = 0.0;
  if (st.do_localize) {
    cpl_res_out = pullback_cpl_pipek_mezey(*st.pm, ref.one_e.overlap, bar_u, plan, bar_c_obs,
                                           n_mo_full, bar_s_ao, n_frz);
  }
  return assemble_rhf_cphf_and_df_gradient(ref, bar_b_can, std::move(bar_c_obs), bar_eps,
                                           std::move(bar_s_ao), cot.bar_j_ao_extra,
                                           cot.bar_3c_ao_extra, plan);
}

/** Stage R3 + R2: Solve sparse LMP2 adjoint system A_lmp2^T(Z) + bar_t0_pao = 0, pull back
 *  PNO eigendecomposition (when present), PAO basis, local fitting, and local 3-center slices
 *  into SparseOrbitalDomainCotangents. */
void pullback_lmp2_pno_pao_and_fit(const SparseReverseState& st, const SparseDlpnoOptions& options,
                                   const std::vector<std::vector<double>>& bar_q_pno_in,
                                   const std::vector<std::vector<double>>& bar_w_pno_in,
                                   const std::vector<std::vector<double>>& bar_pno_occ_in,
                                   const std::vector<std::vector<double>>& bar_k_pno_in,
                                   const std::vector<std::vector<double>>& bar_t0_pno_in,
                                   const std::vector<double>& bar_w_cc_pair_in,
                                   double mp2_total_weight, double mp2_retained_weight,
                                   SparseOrbitalDomainCotangents& cot,
                                   std::size_t& lmp2_adj_iters_out, std::size_t& flops_acc) {
  const auto& ref = *st.ref;
  const auto& plan = options.linalg_plan;
  const auto& pairs = *st.pairs;
  const std::size_t n_pairs = pairs.size();
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_mo = st.n_mo;
  const std::size_t nbf = st.nbf;
  const std::size_t naux = st.naux;
  const std::size_t n_atoms = st.n_atoms;
  const std::size_t vv = n_vir * n_vir;

  std::vector<std::vector<double>> bar_t0_pao(n_pairs);
  std::vector<std::vector<double>> bar_k_pao(n_pairs);
  std::vector<std::vector<double>> bar_p_pao(n_pairs);
  std::vector<std::vector<double>> bar_p_pao_eff(n_pairs);
  std::vector<std::vector<double>> bar_eps_pao(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const std::size_t d = pairs[pid].d_pao;
    bar_t0_pao[pid].assign(d * d, 0.0);
    bar_k_pao[pid].assign(d * d, 0.0);
    bar_p_pao[pid].assign(n_vir * d, 0.0);
    bar_p_pao_eff[pid].assign(n_vir * d, 0.0);
    bar_eps_pao[pid].assign(d, 0.0);
  }

  // 1. Pull back bar_w_cc_pair through w_cc_pair = w_pair * w_e_screen, plus direct MP2 energies
  //    and PNO eigendecomposition -> bar_t0_pao, bar_k_pao, bar_p_pao, cot.bar_w_pair.
  const bool use_e_screen =
      options.enable_pair_energy_screening && (options.mode != SmoothPnoMode::FullCanonical);
  const auto [pno_lo, pno_hi] =
      resolve_smooth_pno_window(options.preset, options.pno_lo, options.pno_hi);

  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t d = sp.d_pao;
    const std::size_t r = sp.r_pno;
    const double mult = (sp.i == sp.j) ? 1.0 : 2.0;

    double pair_e_mp2_pao_weight = mp2_total_weight;
    if (!bar_w_cc_pair_in.empty() && bar_w_cc_pair_in[pid] != 0.0) {
      const double bwcc = bar_w_cc_pair_in[pid];
      cot.bar_w_pair[pid] += bwcc * sp.w_e_screen;
      if (use_e_screen && sp.i != sp.j) {
        const double bw_e = bwcc * sp.w_pair;
        const double abs_e = std::abs(sp.mp2_pair_energy_pao);
        const double sgn = (sp.mp2_pair_energy_pao >= 0.0) ? 1.0 : -1.0;
        pair_e_mp2_pao_weight +=
            bw_e * quintic_smoothstep_deriv(abs_e, options.pair_energy_lo, options.pair_energy_hi) *
            sgn;
      }
    }

    if (d == 0) continue;

    std::vector<double> bar_v(d * d, 0.0), bar_lam(d, 0.0);
    bool need_d_pao_vjp = false;

    // Direct e_mp2_total contribution (either full PAO space or independent MP2-PNO spectral
    // filter W_mp2 T0 W_mp2).
    if (pair_e_mp2_pao_weight != 0.0) {
      if (options.enable_mp2_pno) {
        const auto& u_mat = sp.pno_d_eig.vectors;
        std::vector<double> tmp(d * d, 0.0), t0_hat(d * d, 0.0), k_hat(d * d, 0.0);
        tensor::cpu_gemm('N', 'N', d, d, d, sp.t0_pao.data(), u_mat.data(), tmp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('T', 'N', d, d, d, u_mat.data(), tmp.data(), t0_hat.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'N', d, d, d, sp.k_pao.data(), u_mat.data(), tmp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('T', 'N', d, d, d, u_mat.data(), tmp.data(), k_hat.data(), 1.0, 0.0, plan);
        flops_acc += 8 * d * d * d;

        double e_pao = 0.0;
        const double fac = pair_e_mp2_pao_weight * mult * sp.w_pair;
        std::vector<double> bar_k_hat(d * d, 0.0), bar_t0_hat(d * d, 0.0);
        std::vector<double> bar_w_mp2(d, 0.0);
        for (std::size_t p = 0; p < d; ++p) {
          const double wp = sp.mp2_w_pno[p];
          for (std::size_t q = 0; q < d; ++q) {
            const double wq = sp.mp2_w_pno[q];
            const double u_pq = 2.0 * t0_hat[p * d + q] - t0_hat[q * d + p];
            const double k_pq = k_hat[p * d + q];
            const double k_qp = k_hat[q * d + p];
            const double term = u_pq * k_pq;
            e_pao += (wp * wq) * term;
            bar_k_hat[p * d + q] += fac * (wp * wq) * u_pq;
            bar_t0_hat[p * d + q] += fac * (wp * wq) * (2.0 * k_pq - k_qp);
            bar_w_mp2[p] += fac * wq * term;
            bar_w_mp2[q] += fac * wp * term;
          }
        }
        cot.bar_w_pair[pid] += pair_e_mp2_pao_weight * mult * e_pao;

        auto pullback_full_congruence = [&](const std::vector<double>& m_pao,
                                            const std::vector<double>& bar_m_hat,
                                            std::vector<double>& bar_m_pao) {
          std::vector<double> t_mat(d * d, 0.0), mu_mat(d * d, 0.0);
          tensor::cpu_gemm('N', 'N', d, d, d, u_mat.data(), bar_m_hat.data(), t_mat.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'T', d, d, d, t_mat.data(), u_mat.data(), bar_m_pao.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'N', d, d, d, m_pao.data(), u_mat.data(), mu_mat.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', d, d, d, mu_mat.data(), bar_m_hat.data(), bar_v.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('T', 'N', d, d, d, m_pao.data(), u_mat.data(), mu_mat.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'N', d, d, d, mu_mat.data(), bar_m_hat.data(), bar_v.data(), 1.0,
                           1.0, plan);
          flops_acc += 12 * d * d * d;
        };
        pullback_full_congruence(sp.k_pao, bar_k_hat, bar_k_pao[pid]);
        pullback_full_congruence(sp.t0_pao, bar_t0_hat, bar_t0_pao[pid]);
        for (std::size_t k = 0; k < d; ++k) {
          const double occ_raw = sp.pno_d_eig.values[k];
          if (occ_raw > 0.0 && bar_w_mp2[k] != 0.0) {
            bar_lam[k] += bar_w_mp2[k] *
                          quintic_smoothstep_deriv(occ_raw, options.mp2_pno_lo, options.mp2_pno_hi);
          }
        }
        need_d_pao_vjp = true;
      } else {
        double e_pao = 0.0;
        for (std::size_t a = 0; a < d; ++a) {
          for (std::size_t b = 0; b < d; ++b) {
            const double t_ab = sp.t0_pao[a * d + b];
            const double t_ba = sp.t0_pao[b * d + a];
            const double k_ab = sp.k_pao[a * d + b];
            const double k_ba = sp.k_pao[b * d + a];
            const double u_ab = 2.0 * t_ab - t_ba;
            e_pao += u_ab * k_ab;
            const double fac = pair_e_mp2_pao_weight * mult * sp.w_pair;
            bar_k_pao[pid][a * d + b] += fac * u_ab;
            bar_t0_pao[pid][a * d + b] += fac * (2.0 * k_ab - k_ba);
          }
        }
        cot.bar_w_pair[pid] += pair_e_mp2_pao_weight * mult * e_pao;
      }
    }

    if (r > 0) {
      std::vector<double> bar_kp(r * r, 0.0), bar_t0p(r * r, 0.0);
      if (!bar_k_pno_in.empty() && !bar_k_pno_in[pid].empty()) bar_kp = bar_k_pno_in[pid];
      if (!bar_t0_pno_in.empty() && !bar_t0_pno_in[pid].empty()) bar_t0p = bar_t0_pno_in[pid];

      // Direct e_mp2_retained contribution (weight -1 when CCSD active, 0 for MP2-only).
      if (mp2_retained_weight != 0.0) {
        double e_pno = 0.0;
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t b = 0; b < r; ++b) {
            const double t_ab = sp.t0_pno[a * r + b];
            const double t_ba = sp.t0_pno[b * r + a];
            const double k_ab = sp.k_pno[a * r + b];
            const double k_ba = sp.k_pno[b * r + a];
            const double u_ab = 2.0 * t_ab - t_ba;
            e_pno += u_ab * k_ab;
            const double fac = mp2_retained_weight * mult * sp.w_pair;
            bar_kp[a * r + b] += fac * u_ab;
            bar_t0p[a * r + b] += fac * (2.0 * k_ab - k_ba);
          }
        }
        cot.bar_w_pair[pid] += mp2_retained_weight * mult * e_pno;
      }

      const bool has_bq = !bar_q_pno_in.empty() && !bar_q_pno_in[pid].empty();
      const bool has_bw = !bar_w_pno_in.empty() && !bar_w_pno_in[pid].empty();
      const bool has_bo = !bar_pno_occ_in.empty() && !bar_pno_occ_in[pid].empty();
      double max_pno_cot = 0.0;
      for (double v : bar_kp) max_pno_cot = std::max(max_pno_cot, std::abs(v));
      for (double v : bar_t0p) max_pno_cot = std::max(max_pno_cot, std::abs(v));
      if (has_bq) {
        for (double v : bar_q_pno_in[pid]) max_pno_cot = std::max(max_pno_cot, std::abs(v));
      }
      if (has_bw) {
        for (double v : bar_w_pno_in[pid]) max_pno_cot = std::max(max_pno_cot, std::abs(v));
      }
      if (has_bo) {
        for (double v : bar_pno_occ_in[pid]) max_pno_cot = std::max(max_pno_cot, std::abs(v));
      }
      if (max_pno_cot > 0.0) {
        // Pull back Q_p = P_p * U_keep, K_pno = U_keep^T K_pao U_keep,
        // T0_pno = U_keep^T T0_pao U_keep.
        std::vector<double> bar_u_keep(d * r, 0.0);
        if (has_bq) {
          tensor::cpu_gemm('N', 'T', n_vir, d, r, bar_q_pno_in[pid].data(), sp.pno_u_keep.data(),
                           bar_p_pao[pid].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('T', 'N', d, r, n_vir, sp.p_pao.data(), bar_q_pno_in[pid].data(),
                           bar_u_keep.data(), 1.0, 1.0, plan);
          flops_acc += 4 * n_vir * d * r;
        }

        auto pullback_congruence = [&](const std::vector<double>& m_pao,
                                       const std::vector<double>& bar_m_pno,
                                       std::vector<double>& bar_m_pao) {
          std::vector<double> tmp(d * r, 0.0);
          tensor::cpu_gemm('N', 'N', d, r, r, sp.pno_u_keep.data(), bar_m_pno.data(), tmp.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', d, d, r, tmp.data(), sp.pno_u_keep.data(), bar_m_pao.data(),
                           1.0, 1.0, plan);
          std::vector<double> mu(d * r, 0.0);
          tensor::cpu_gemm('N', 'N', d, r, d, m_pao.data(), sp.pno_u_keep.data(), mu.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'T', d, r, r, mu.data(), bar_m_pno.data(), bar_u_keep.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('T', 'N', d, r, d, m_pao.data(), sp.pno_u_keep.data(), mu.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', d, r, r, mu.data(), bar_m_pno.data(), bar_u_keep.data(), 1.0,
                           1.0, plan);
          flops_acc += 2 * (3 * d * r * r + 3 * d * d * r);
        };
        pullback_congruence(sp.k_pao, bar_kp, bar_k_pao[pid]);
        pullback_congruence(sp.t0_pao, bar_t0p, bar_t0_pao[pid]);

        for (std::size_t col = 0; col < r; ++col) {
          const std::size_t k = sp.pno_kept_cols[col];
          for (std::size_t a = 0; a < d; ++a) bar_v[a * d + k] += bar_u_keep[a * r + col];
          const double occ_raw = sp.pno_d_eig.values[k];
          if (occ_raw > 0.0) {
            if (has_bo) bar_lam[k] += bar_pno_occ_in[pid][col];
            if (has_bw && options.mode == SmoothPnoMode::SmoothQuintic) {
              bar_lam[k] +=
                  bar_w_pno_in[pid][col] * quintic_smoothstep_deriv(occ_raw, pno_lo, pno_hi);
            }
          }
        }
        need_d_pao_vjp = true;
      }
    }

    if (!need_d_pao_vjp) continue;

    // Pull back combined MP2-PNO + CC-PNO (bar_v, bar_lam) through D_pao eigendecomposition ->
    // bar_D_pao -> bar_t0_pao.
    const auto bar_d_pao = sym_eigen_vjp(sp.pno_d_eig, bar_v, bar_lam, d, plan, flops_acc);
    const double scale = (sp.i == sp.j) ? 0.5 : 1.0;
    std::vector<double> t_tilde(d * d, 0.0);
    for (std::size_t a = 0; a < d; ++a) {
      for (std::size_t b = 0; b < d; ++b) {
        t_tilde[a * d + b] = 2.0 * sp.t0_pao[a * d + b] - sp.t0_pao[b * d + a];
      }
    }
    std::vector<double> bar_tt(d * d, 0.0);
    tensor::cpu_gemm('N', 'N', d, d, d, sp.t0_pao.data(), bar_d_pao.data(), bar_tt.data(), scale,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', d, d, d, bar_d_pao.data(), sp.t0_pao.data(), bar_tt.data(), scale,
                     1.0, plan);
    tensor::cpu_gemm('N', 'N', d, d, d, t_tilde.data(), bar_d_pao.data(), bar_t0_pao[pid].data(),
                     scale, 1.0, plan);
    tensor::cpu_gemm('N', 'N', d, d, d, bar_d_pao.data(), t_tilde.data(), bar_t0_pao[pid].data(),
                     scale, 1.0, plan);
    flops_acc += 8 * d * d * d;
    for (std::size_t a = 0; a < d; ++a) {
      for (std::size_t b = 0; b < d; ++b) {
        bar_t0_pao[pid][a * d + b] += 2.0 * bar_tt[a * d + b] - bar_tt[b * d + a];
      }
    }
  }

  // 2. Solve sparse LMP2 adjoint system: A_lmp2^T(Z) + bar_t0_pao = 0.
  std::size_t lmp2_packed_len = 0;
  std::vector<std::size_t> lmp2_offsets(n_pairs, 0);
  std::vector<std::vector<double>> z_lmp2(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t d = sp.d_pao;
    lmp2_offsets[pid] = lmp2_packed_len;
    lmp2_packed_len += d * d;
    z_lmp2[pid].assign(d * d, 0.0);
    if (d == 0) continue;
    // Symmetrize bar_t0_pao for diagonal pairs (since forward T0[i, i] is symmetric).
    if (sp.i == sp.j) {
      for (std::size_t a = 0; a < d; ++a) {
        for (std::size_t b = a + 1; b < d; ++b) {
          const double s = 0.5 * (bar_t0_pao[pid][a * d + b] + bar_t0_pao[pid][b * d + a]);
          bar_t0_pao[pid][a * d + b] = s;
          bar_t0_pao[pid][b * d + a] = s;
        }
      }
    }
    const double fii = (*st.f_loc)[sp.i * n_mo + sp.i];
    const double fjj = (*st.f_loc)[sp.j * n_mo + sp.j];
    for (std::size_t a = 0; a < d; ++a) {
      for (std::size_t b = 0; b < d; ++b) {
        const std::size_t idx = a * d + b;
        z_lmp2[pid][idx] = -bar_t0_pao[pid][idx] / (sp.eps_pao[a] + sp.eps_pao[b] - fii - fjj);
      }
    }
  }

  double max_f_offdiag = 0.0;
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      if (i != j) max_f_offdiag = std::max(max_f_offdiag, std::abs((*st.f_loc)[i * n_mo + j]));
    }
  }

  if (max_f_offdiag > 1.0e-14 && lmp2_packed_len > 0) {
    std::vector<std::vector<double>> res_z(n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      res_z[pid].assign(pairs[pid].d_pao * pairs[pid].d_pao, 0.0);
    }
    std::vector<std::vector<double>> diis_vecs, diis_errs;
    std::vector<double> empty_v;
    bool converged = false;

    for (std::size_t iter = 1; iter <= options.lmp2_adjoint_max_iterations; ++iter) {
      // Diagonal part: bar_t0_pao + (eps_a + eps_b - f_ii - f_jj) * Z.
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t d = sp.d_pao;
        if (d == 0) continue;
        const double fii = (*st.f_loc)[sp.i * n_mo + sp.i];
        const double fjj = (*st.f_loc)[sp.j * n_mo + sp.j];
        for (std::size_t a = 0; a < d; ++a) {
          for (std::size_t b = 0; b < d; ++b) {
            const std::size_t idx = a * d + b;
            res_z[pid][idx] = bar_t0_pao[pid][idx] +
                              (sp.eps_pao[a] + sp.eps_pao[b] - fii - fjj) * z_lmp2[pid][idx];
          }
        }
      }

      // Exact transpose of Stage 3 1-orbital-slice off-diagonal Fock coupling.
      for (std::size_t m = 0; m < n_occ; ++m) {
        const auto& nbrs = (*st.occ_neighbors)[m];
        const std::size_t deg = nbrs.size();
        if (deg <= 1) continue;

        // Forward added -proj into res[n, m] (n<=m) and -proj^T into res[m, n] (n>=m).
        // Therefore transpose lifts Z_eff[n, m] = (n<m ? Z : (n>m ? Z^T : Z + Z^T)).
        std::vector<double> z_slice(deg * vv, 0.0);
        for (std::size_t ni = 0; ni < deg; ++ni) {
          const std::size_t n = nbrs[ni];
          const std::size_t pid = (*st.pair_lookup)[n * n_occ + m];
          if (pid == kInvalidPair) continue;
          const auto& sp = pairs[pid];
          const std::size_t d = sp.d_pao;
          if (d == 0) continue;
          std::vector<double> z_loc(d * d, 0.0);
          if (n < m) {
            z_loc = z_lmp2[pid];
          } else if (n > m) {
            for (std::size_t a = 0; a < d; ++a) {
              for (std::size_t b = 0; b < d; ++b) z_loc[a * d + b] = z_lmp2[pid][b * d + a];
            }
          } else {
            for (std::size_t a = 0; a < d; ++a) {
              for (std::size_t b = 0; b < d; ++b) {
                z_loc[a * d + b] = z_lmp2[pid][a * d + b] + z_lmp2[pid][b * d + a];
              }
            }
          }
          std::vector<double> tmp(n_vir * d, 0.0);
          tensor::cpu_gemm('N', 'N', n_vir, d, d, sp.p_pao_eff.data(), z_loc.data(), tmp.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, d, tmp.data(), sp.p_pao_eff.data(),
                           z_slice.data() + ni * vv, 1.0, 0.0, plan);
          flops_acc += 2 * (n_vir * d * d + vv * d);
        }

        // f_sub_t[ki, ni] = (n != k) ? f_loc[n, k] : 0.
        std::vector<double> f_sub_t(deg * deg, 0.0);
        for (std::size_t ki = 0; ki < deg; ++ki) {
          const std::size_t k = nbrs[ki];
          for (std::size_t ni = 0; ni < deg; ++ni) {
            const std::size_t n = nbrs[ni];
            if (n != k) f_sub_t[ki * deg + ni] = (*st.f_loc)[n * n_mo + k];
          }
        }
        std::vector<double> fz_slice(deg * vv, 0.0);
        tensor::cpu_gemm('N', 'N', deg, vv, deg, f_sub_t.data(), z_slice.data(), fz_slice.data(),
                         1.0, 0.0, plan);
        flops_acc += 2 * deg * deg * vv;

        // Project back onto qid = (k, m) weighted by w_coup(k, m), transposing if k > m.
        for (std::size_t ki = 0; ki < deg; ++ki) {
          const std::size_t k = nbrs[ki];
          const std::size_t qid = (*st.pair_lookup)[k * n_occ + m];
          if (qid == kInvalidPair) continue;
          const auto& sq = pairs[qid];
          const std::size_t dq = sq.d_pao;
          if (dq == 0) continue;
          const double w_coup = options.enable_pair_screening ? sq.w_pair : 1.0;
          if (w_coup <= 0.0) continue;
          std::vector<double> tmp(n_vir * dq, 0.0), proj(dq * dq, 0.0);
          tensor::cpu_gemm('N', 'N', n_vir, dq, n_vir, fz_slice.data() + ki * vv,
                           sq.p_pao_eff.data(), tmp.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', dq, dq, n_vir, sq.p_pao_eff.data(), tmp.data(), proj.data(),
                           w_coup, 0.0, plan);
          flops_acc += 2 * (vv * dq + n_vir * dq * dq);

          if (k <= m) {
            for (std::size_t idx = 0; idx < dq * dq; ++idx) res_z[qid][idx] -= proj[idx];
          } else {
            for (std::size_t a = 0; a < dq; ++a) {
              for (std::size_t b = 0; b < dq; ++b) {
                res_z[qid][a * dq + b] -= proj[b * dq + a];
              }
            }
          }
        }
      }

      double rsq = 0.0;
      std::vector<double> z_packed(lmp2_packed_len, 0.0), dz_packed(lmp2_packed_len, 0.0);
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const std::size_t d = sp.d_pao;
        if (d == 0) continue;
        if (sp.i == sp.j) {
          for (std::size_t a = 0; a < d; ++a) {
            for (std::size_t b = a + 1; b < d; ++b) {
              const double s = 0.5 * (res_z[pid][a * d + b] + res_z[pid][b * d + a]);
              res_z[pid][a * d + b] = s;
              res_z[pid][b * d + a] = s;
            }
          }
        }
        const double fii = (*st.f_loc)[sp.i * n_mo + sp.i];
        const double fjj = (*st.f_loc)[sp.j * n_mo + sp.j];
        const std::size_t off = lmp2_offsets[pid];
        for (std::size_t a = 0; a < d; ++a) {
          for (std::size_t b = 0; b < d; ++b) {
            const std::size_t idx = a * d + b;
            rsq += res_z[pid][idx] * res_z[pid][idx];
            const double dz = -res_z[pid][idx] / (sp.eps_pao[a] + sp.eps_pao[b] - fii - fjj);
            dz_packed[off + idx] = dz;
            z_packed[off + idx] = z_lmp2[pid][idx] + dz;
          }
        }
      }

      lmp2_adj_iters_out = iter;
      const double rms = std::sqrt(rsq / static_cast<double>(lmp2_packed_len));
      if (rms < options.lmp2_adjoint_tolerance) {
        converged = true;
        break;
      }
      if (diis_vecs.size() == 8) {
        diis_vecs.erase(diis_vecs.begin());
        diis_errs.erase(diis_errs.begin());
      }
      diis_vecs.push_back(z_packed);
      diis_errs.push_back(std::move(dz_packed));
      extrapolate_pulay_diis(diis_vecs, diis_errs, z_packed, empty_v, lmp2_packed_len, 0);
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const std::size_t d = pairs[pid].d_pao;
        if (d > 0) std::copy_n(z_packed.data() + lmp2_offsets[pid], d * d, z_lmp2[pid].data());
      }
    }
    if (!converged) {
      throw std::runtime_error("SparseDlpno LMP2 adjoint failed to converge");
    }
  } else {
    lmp2_adj_iters_out = 1;
  }

  // 3. Accumulate <Z_lmp2, dR_lmp2 / d(K_pao, eps_pao, f_loc, P_pao, w_pair)>.
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t d = sp.d_pao;
    if (d == 0) continue;
    double zt_sum = 0.0;
    for (std::size_t a = 0; a < d; ++a) {
      for (std::size_t b = 0; b < d; ++b) {
        const std::size_t idx = a * d + b;
        const double zv = z_lmp2[pid][idx];
        const double zt = zv * sp.t0_pao[idx];
        bar_k_pao[pid][idx] += zv;
        bar_eps_pao[pid][a] += zt;
        bar_eps_pao[pid][b] += zt;
        zt_sum += zt;
      }
    }
    cot.bar_f_loc[sp.i * n_mo + sp.i] -= zt_sum;
    cot.bar_f_loc[sp.j * n_mo + sp.j] -= zt_sum;
  }

  if (max_f_offdiag > 1.0e-14 && lmp2_packed_len > 0) {
    for (std::size_t m = 0; m < n_occ; ++m) {
      const auto& nbrs = (*st.occ_neighbors)[m];
      const std::size_t deg = nbrs.size();
      if (deg <= 1) continue;

      std::vector<double> t_slice(deg * vv, 0.0);
      std::vector<double> t_slice_unw(deg * vv, 0.0);
      std::vector<double> z_slice(deg * vv, 0.0);
      for (std::size_t ki = 0; ki < deg; ++ki) {
        const std::size_t k = nbrs[ki];
        const std::size_t qid = (*st.pair_lookup)[k * n_occ + m];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t dq = sq.d_pao;
        if (dq == 0) continue;
        const double w_coup = options.enable_pair_screening ? sq.w_pair : 1.0;
        std::vector<double> tmp(n_vir * dq, 0.0);
        const char tr_t = (k <= m) ? 'N' : 'T';
        tensor::cpu_gemm('N', tr_t, n_vir, dq, dq, sq.p_pao_eff.data(), sq.t0_pao.data(),
                         tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, dq, tmp.data(), sq.p_pao_eff.data(),
                         t_slice_unw.data() + ki * vv, 1.0, 0.0, plan);
        for (std::size_t u = 0; u < vv; ++u) {
          t_slice[ki * vv + u] = w_coup * t_slice_unw[ki * vv + u];
        }
        std::vector<double> z_loc(dq * dq, 0.0);
        if (k < m) {
          z_loc = z_lmp2[qid];
        } else if (k > m) {
          for (std::size_t a = 0; a < dq; ++a) {
            for (std::size_t b = 0; b < dq; ++b) z_loc[a * dq + b] = z_lmp2[qid][b * dq + a];
          }
        } else {
          for (std::size_t a = 0; a < dq; ++a) {
            for (std::size_t b = 0; b < dq; ++b) {
              z_loc[a * dq + b] = z_lmp2[qid][a * dq + b] + z_lmp2[qid][b * dq + a];
            }
          }
        }
        tensor::cpu_gemm('N', 'N', n_vir, dq, dq, sq.p_pao_eff.data(), z_loc.data(), tmp.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, dq, tmp.data(), sq.p_pao_eff.data(),
                         z_slice.data() + ki * vv, 1.0, 0.0, plan);
        flops_acc += 4 * (n_vir * dq * dq + vv * dq);
      }

      // bar_f_loc[n, k] -= <z_slice[n], t_slice[k]> for n != k.
      std::vector<double> zt_mat(deg * deg, 0.0);
      tensor::cpu_gemm('N', 'T', deg, deg, vv, z_slice.data(), t_slice.data(), zt_mat.data(), 1.0,
                       0.0, plan);
      std::vector<double> f_sub(deg * deg, 0.0), f_sub_t(deg * deg, 0.0);
      for (std::size_t ni = 0; ni < deg; ++ni) {
        const std::size_t n = nbrs[ni];
        for (std::size_t ki = 0; ki < deg; ++ki) {
          const std::size_t k = nbrs[ki];
          if (n != k) {
            cot.bar_f_loc[n * n_mo + k] -= zt_mat[ni * deg + ki];
            f_sub[ni * deg + ki] = (*st.f_loc)[n * n_mo + k];
            f_sub_t[ki * deg + ni] = (*st.f_loc)[n * n_mo + k];
          }
        }
      }
      // ft_slice = f_sub * t_slice (for receiver P_pao cotangent),
      // fz_slice = f_sub^T * z_slice (for source P_pao & w_pair cotangents).
      std::vector<double> ft_slice(deg * vv, 0.0), fz_slice(deg * vv, 0.0);
      tensor::cpu_gemm('N', 'N', deg, vv, deg, f_sub.data(), t_slice.data(), ft_slice.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', deg, vv, deg, f_sub_t.data(), z_slice.data(), fz_slice.data(), 1.0,
                       0.0, plan);
      flops_acc += 6 * deg * deg * vv;

      for (std::size_t idx_i = 0; idx_i < deg; ++idx_i) {
        const std::size_t o = nbrs[idx_i];
        const std::size_t pid = (*st.pair_lookup)[o * n_occ + m];
        if (pid == kInvalidPair) continue;
        const auto& sp = pairs[pid];
        const std::size_t d = sp.d_pao;
        if (d == 0) continue;

        // Source w_pair cotangent: -<fz_slice[o], t_slice_unw[o]>
        if (options.enable_pair_screening) {
          double bw = 0.0;
          const double* fz = fz_slice.data() + idx_i * vv;
          const double* tu = t_slice_unw.data() + idx_i * vv;
          for (std::size_t u = 0; u < vv; ++u) bw -= fz[u] * tu[u];
          cot.bar_w_pair[pid] += bw;
        }

        // Source P_pao_eff cotangent: -w_coup * (fz * P_eff * T_dir^T + fz^T * P_eff * T_dir)
        const double w_coup = options.enable_pair_screening ? sp.w_pair : 1.0;
        if (w_coup > 0.0) {
          std::vector<double> fp(n_vir * d, 0.0);
          const double* fz = fz_slice.data() + idx_i * vv;
          const char tr_t = (o <= m) ? 'N' : 'T';
          const char tr_tt = (o <= m) ? 'T' : 'N';
          tensor::cpu_gemm('N', 'N', n_vir, d, n_vir, fz, sp.p_pao_eff.data(), fp.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', tr_tt, n_vir, d, d, fp.data(), sp.t0_pao.data(),
                           bar_p_pao_eff[pid].data(), -w_coup, 1.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, d, n_vir, fz, sp.p_pao_eff.data(), fp.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', tr_t, n_vir, d, d, fp.data(), sp.t0_pao.data(),
                           bar_p_pao_eff[pid].data(), -w_coup, 1.0, plan);
          flops_acc += 4 * (vv * d + n_vir * d * d);
        }

        // Receiver P_pao_eff cotangent from -<Z_eff, P_eff^T ft_slice P_eff>:
        //   bar_P_eff -= ft_slice * P_eff * Z_eff^T + ft_slice^T * P_eff * Z_eff.
        std::vector<double> z_loc(d * d, 0.0);
        if (o < m) {
          z_loc = z_lmp2[pid];
        } else if (o > m) {
          for (std::size_t a = 0; a < d; ++a) {
            for (std::size_t b = 0; b < d; ++b) z_loc[a * d + b] = z_lmp2[pid][b * d + a];
          }
        } else {
          for (std::size_t a = 0; a < d; ++a) {
            for (std::size_t b = 0; b < d; ++b) {
              z_loc[a * d + b] = z_lmp2[pid][a * d + b] + z_lmp2[pid][b * d + a];
            }
          }
        }
        std::vector<double> fp(n_vir * d, 0.0);
        const double* ft = ft_slice.data() + idx_i * vv;
        tensor::cpu_gemm('N', 'N', n_vir, d, n_vir, ft, sp.p_pao_eff.data(), fp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'T', n_vir, d, d, fp.data(), z_loc.data(), bar_p_pao_eff[pid].data(),
                         -1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, d, n_vir, ft, sp.p_pao_eff.data(), fp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'N', n_vir, d, d, fp.data(), z_loc.data(), bar_p_pao_eff[pid].data(),
                         -1.0, 1.0, plan);
        flops_acc += 4 * (vv * d + n_vir * d * d);
      }
    }
  }

  // 4. Pull back bar_k_pao[pid] (Stage 2 exchange integral assembly) and
  //    bar_p_pao / bar_p_pao_eff / bar_eps_pao using cached local_3c_orb_half_ao + ONE deferred
  //    3-center AO sweep (eliminating O(n_pairs * m_aux * nbf^2) per-pair AO recomputation!).
  const bool has_local_3c_cache =
      (st.local_3c_orb_half_ao != nullptr && st.local_3c_orb_aux_slot != nullptr &&
       st.local_3c_orb_half_ao->size() == n_occ &&
       st.local_3c_orb_aux_slot->size() == n_occ * naux);
  std::vector<std::vector<double>> bar_h_orb_mp2(has_local_3c_cache ? n_occ : 0);
  std::vector<unsigned char> bar_h_orb_touched(has_local_3c_cache ? n_occ : 0, 0);
  if (has_local_3c_cache) {
    for (std::size_t o = 0; o < n_occ; ++o) {
      bar_h_orb_mp2[o].assign((*st.local_3c_orb_half_ao)[o].size(), 0.0);
    }
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t d = sp.d_pao;
    const std::size_t m_aux = sp.fit.active_aux.size();
    if (d > 0 && m_aux > 0) {
      if (sp.fit.use_global_df) {
        std::vector<double> bi_p(naux * d, 0.0), bj_p(naux * d, 0.0);
        tensor::cpu_gemm('N', 'N', naux, d, n_vir, (*st.b_ov_by_occ)[sp.i].data(),
                         sp.p_pao_eff.data(), bi_p.data(), 1.0, 0.0, plan);
        if (sp.i != sp.j) {
          tensor::cpu_gemm('N', 'N', naux, d, n_vir, (*st.b_ov_by_occ)[sp.j].data(),
                           sp.p_pao_eff.data(), bj_p.data(), 1.0, 0.0, plan);
        }
        const double* bjp_ptr = (sp.i == sp.j) ? bi_p.data() : bj_p.data();
        std::vector<double> bar_bi(naux * d, 0.0), bar_bj(naux * d, 0.0);
        // K_pao = bi^T * bj -> bar_bi = bj * bar_k^T, bar_bj = bi * bar_k.
        tensor::cpu_gemm('N', 'T', naux, d, d, bjp_ptr, bar_k_pao[pid].data(), bar_bi.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', naux, d, d, bi_p.data(), bar_k_pao[pid].data(), bar_bj.data(),
                         1.0, 0.0, plan);
        if (sp.i == sp.j) {
          for (std::size_t k = 0; k < naux * d; ++k) bar_bi[k] += bar_bj[k];
        }
        // Pull back bi_p = b_ov[i] * P_pao_eff -> bar_b_ov, bar_p_pao_eff.
        auto pull_bov_p = [&](std::size_t occ_idx, const std::vector<double>& bar_b) {
          tensor::cpu_gemm('T', 'N', n_vir, d, naux, (*st.b_ov_by_occ)[occ_idx].data(),
                           bar_b.data(), bar_p_pao_eff[pid].data(), 1.0, 1.0, plan);
          std::vector<double> bar_bov_o(naux * n_vir, 0.0);
          tensor::cpu_gemm('N', 'T', naux, n_vir, d, bar_b.data(), sp.p_pao_eff.data(),
                           bar_bov_o.data(), 1.0, 0.0, plan);
          for (std::size_t p = 0; p < naux; ++p) {
            double* dst = cot.bar_b_ov.data() + (p * n_occ + occ_idx) * n_vir;
            const double* src = bar_bov_o.data() + p * n_vir;
            for (std::size_t a = 0; a < n_vir; ++a) dst[a] += src[a];
          }
          flops_acc += 4 * naux * n_vir * d;
        };
        pull_bov_p(sp.i, bar_bi);
        if (sp.i != sp.j) pull_bov_p(sp.j, bar_bj);
      } else {
        // Local DF: c_pao = c_vir * p_pao_eff; ei = H_orb[i, active_aux] * c_pao; fi = L_fit * ei;
        // K_pao = fi^T * fj. Reuse cached st.local_3c_orb_half_ao and defer 3c AO sweep!
        std::vector<double> c_pao(nbf * d, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, d, n_vir, st.c_vir->data(), sp.p_pao_eff.data(),
                         c_pao.data(), 1.0, 0.0, plan);
        flops_acc += 2 * nbf * d * n_vir;
        auto gather_h_mp2 = [&](std::size_t occ_idx, std::vector<double>& h_out, bool& all_cached) {
          h_out.assign(m_aux * nbf, 0.0);
          all_cached = has_local_3c_cache;
          if (all_cached) {
            const std::size_t* slot_row = st.local_3c_orb_aux_slot->data() + occ_idx * naux;
            const auto& h_orb = (*st.local_3c_orb_half_ao)[occ_idx];
            for (std::size_t q = 0; q < m_aux; ++q) {
              const std::size_t sl = slot_row[sp.fit.active_aux[q]];
              if (sl == kInvalidPair) {
                all_cached = false;
                break;
              }
              std::copy_n(h_orb.data() + sl * nbf, nbf, h_out.data() + q * nbf);
            }
          }
          if (!all_cached) {
            std::vector<double> l_col(nbf, 0.0), ao_slice(nbf * nbf, 0.0);
            for (std::size_t nu = 0; nu < nbf; ++nu) l_col[nu] = (*st.l_occ)[nu * n_occ + occ_idx];
            for (std::size_t q = 0; q < m_aux; ++q) {
              const std::size_t s = sp.fit.active_aux[q];
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                for (std::size_t nu = 0; nu < nbf; ++nu) {
                  ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
                }
              }
              tensor::cpu_gemv('N', nbf, nbf, ao_slice.data(), l_col.data(), h_out.data() + q * nbf,
                               1.0, 0.0, plan);
            }
            flops_acc += 2 * m_aux * nbf * nbf;
          }
        };
        const double* l_ptr = sp.fit.use_ref_w_metric ? ref.w_metric.data() : sp.fit.l_fit.data();
        std::vector<double> hi_mat, hj_mat;
        bool hi_cached = false, hj_cached = false;
        gather_h_mp2(sp.i, hi_mat, hi_cached);
        std::vector<double> ei_p(m_aux * d, 0.0), fi_p(m_aux * d, 0.0);
        tensor::cpu_gemm('N', 'N', m_aux, d, nbf, hi_mat.data(), c_pao.data(), ei_p.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', m_aux, d, m_aux, l_ptr, ei_p.data(), fi_p.data(), 1.0, 0.0,
                         plan);
        flops_acc += 2 * m_aux * d * (nbf + m_aux);
        std::vector<double> ej_p, fj_p;
        if (sp.i != sp.j) {
          gather_h_mp2(sp.j, hj_mat, hj_cached);
          ej_p.assign(m_aux * d, 0.0);
          fj_p.assign(m_aux * d, 0.0);
          tensor::cpu_gemm('N', 'N', m_aux, d, nbf, hj_mat.data(), c_pao.data(), ej_p.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', m_aux, d, m_aux, l_ptr, ej_p.data(), fj_p.data(), 1.0, 0.0,
                           plan);
          flops_acc += 2 * m_aux * d * (nbf + m_aux);
        }
        const double* fjp = (sp.i == sp.j) ? fi_p.data() : fj_p.data();
        std::vector<double> bar_fi(m_aux * d, 0.0), bar_fj(m_aux * d, 0.0);
        tensor::cpu_gemm('N', 'T', m_aux, d, d, fjp, bar_k_pao[pid].data(), bar_fi.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'N', m_aux, d, d, fi_p.data(), bar_k_pao[pid].data(), bar_fj.data(),
                         1.0, 0.0, plan);
        if (sp.i == sp.j) {
          for (std::size_t k = 0; k < m_aux * d; ++k) bar_fi[k] += bar_fj[k];
        }
        std::vector<double> bar_l_fit(m_aux * m_aux, 0.0);
        std::vector<double> bar_ei(m_aux * d, 0.0);
        tensor::cpu_gemm('N', 'T', m_aux, m_aux, d, bar_fi.data(), ei_p.data(), bar_l_fit.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', m_aux, d, m_aux, l_ptr, bar_fi.data(), bar_ei.data(), 1.0, 0.0,
                         plan);
        std::vector<double> bar_c_pao(nbf * d, 0.0);
        auto defer_or_pull_ov = [&](std::size_t occ_idx, const std::vector<double>& h_mat,
                                    bool is_cached, const std::vector<double>& bar_e) {
          if (is_cached) {
            tensor::cpu_gemm('T', 'N', nbf, d, m_aux, h_mat.data(), bar_e.data(), bar_c_pao.data(),
                             1.0, 1.0, plan);
            std::vector<double> bar_h(m_aux * nbf, 0.0);
            tensor::cpu_gemm('N', 'T', m_aux, nbf, d, bar_e.data(), c_pao.data(), bar_h.data(), 1.0,
                             0.0, plan);
            const std::size_t* slot_row = st.local_3c_orb_aux_slot->data() + occ_idx * naux;
            auto& dst_orb = bar_h_orb_mp2[occ_idx];
            bar_h_orb_touched[occ_idx] = 1;
            for (std::size_t q = 0; q < m_aux; ++q) {
              const std::size_t sl = slot_row[sp.fit.active_aux[q]];
              double* dst = dst_orb.data() + sl * nbf;
              const double* src = bar_h.data() + q * nbf;
              for (std::size_t mu = 0; mu < nbf; ++mu) dst[mu] += src[mu];
            }
            flops_acc += 4 * m_aux * nbf * d;
          } else {
            pullback_local_3c_ov(ref, *st.l_occ, n_occ, c_pao, sp.fit.active_aux, occ_idx, d, bar_e,
                                 cot.bar_l_occ, bar_c_pao, cot.bar_3c_ao_extra, plan, flops_acc);
          }
        };
        defer_or_pull_ov(sp.i, hi_mat, hi_cached, bar_ei);
        if (sp.i != sp.j) {
          std::vector<double> bar_ej(m_aux * d, 0.0);
          tensor::cpu_gemm('N', 'T', m_aux, m_aux, d, bar_fj.data(), ej_p.data(), bar_l_fit.data(),
                           1.0, 1.0, plan);
          tensor::cpu_gemm('T', 'N', m_aux, d, m_aux, l_ptr, bar_fj.data(), bar_ej.data(), 1.0, 0.0,
                           plan);
          defer_or_pull_ov(sp.j, hj_mat, hj_cached, bar_ej);
        }
        // Pull back c_pao = c_vir * p_pao_eff.
        tensor::cpu_gemm('N', 'T', nbf, n_vir, d, bar_c_pao.data(), sp.p_pao_eff.data(),
                         cot.bar_c_vir.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, d, nbf, st.c_vir->data(), bar_c_pao.data(),
                         bar_p_pao_eff[pid].data(), 1.0, 1.0, plan);
        flops_acc += 4 * nbf * n_vir * d;

        // Pull back bar_l_fit through build_local_fit_factor -> bar_j_ao_extra, bar_w_fit_atom.
        std::vector<double> bar_w_act;
        pullback_local_fit_factor(sp.fit, naux, bar_l_fit, cot.bar_j_ao_extra,
                                  cot.bar_w_metric_extra, cot.bar_p_proj_extra,
                                  cot.bar_j_kept_extra, bar_w_act, plan, flops_acc);
        for (std::size_t a = 0; a < m_aux; ++a) {
          const std::size_t p = sp.fit.active_aux[a];
          const std::size_t atom = static_cast<std::size_t>((*st.aux_atoms)[p]);
          const double wi = (*st.w_fit_atom)[sp.i * n_atoms + atom];
          const double wj = (*st.w_fit_atom)[sp.j * n_atoms + atom];
          const double bw = bar_w_act[a];
          cot.bar_w_fit_atom[sp.i * n_atoms + atom] += bw * (1.0 - wj);
          cot.bar_w_fit_atom[sp.j * n_atoms + atom] += bw * (1.0 - wi);
        }
      }
    }

    // Pull back bar_p_pao, bar_p_pao_eff, bar_eps_pao through build_compressed_pao_basis.
    std::vector<double> bar_w_pao_ij(nbf, 0.0);
    pullback_compressed_pao_basis(sp.pao_rev, *st.eps_vir, *st.u_v, n_vir, bar_p_pao[pid],
                                  bar_p_pao_eff[pid], bar_eps_pao[pid], cot.bar_eps_vir,
                                  cot.bar_u_v, bar_w_pao_ij, plan, flops_acc);
    if (options.enable_pao_domain && !sp.pao_rev.all_unit && d > 0) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double bw = bar_w_pao_ij[mu];
        if (bw == 0.0) continue;
        cot.bar_w_pao_i[sp.i * nbf + mu] += bw * (1.0 - (*st.w_pao_i)[sp.j * nbf + mu]);
        cot.bar_w_pao_i[sp.j * nbf + mu] += bw * (1.0 - (*st.w_pao_i)[sp.i * nbf + mu]);
      }
    }
  }

  // Single batched AO 3-center sweep flushing accumulated bar_h_orb_mp2 -> bar_l_occ &
  // bar_3c_ao_extra!
  if (has_local_3c_cache) {
    bool any_touched = false;
    for (unsigned char t : bar_h_orb_touched) {
      if (t) {
        any_touched = true;
        break;
      }
    }
    if (any_touched) {
      std::vector<double> ao_slice(nbf * nbf, 0.0), bar_s_mat(nbf * nbf, 0.0);
      std::vector<std::size_t> orbs_s;
      std::vector<double> bh_sub, l_sub, bl_sub;
      for (std::size_t s = 0; s < naux; ++s) {
        orbs_s.clear();
        for (std::size_t o = 0; o < n_occ; ++o) {
          if (!bar_h_orb_touched[o]) continue;
          const std::size_t sl = (*st.local_3c_orb_aux_slot)[o * naux + s];
          if (sl == kInvalidPair) continue;
          const double* row = bar_h_orb_mp2[o].data() + sl * nbf;
          double rmax = 0.0;
          for (std::size_t mu = 0; mu < nbf; ++mu) rmax = std::max(rmax, std::abs(row[mu]));
          if (rmax > 0.0) orbs_s.push_back(o);
        }
        const std::size_t ks = orbs_s.size();
        if (ks == 0) continue;
        bh_sub.assign(nbf * ks, 0.0);
        l_sub.assign(nbf * ks, 0.0);
        for (std::size_t c = 0; c < ks; ++c) {
          const std::size_t o = orbs_s[c];
          const std::size_t sl = (*st.local_3c_orb_aux_slot)[o * naux + s];
          const double* bh_row = bar_h_orb_mp2[o].data() + sl * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            bh_sub[mu * ks + c] = bh_row[mu];
            l_sub[mu * ks + c] = (*st.l_occ)[mu * n_occ + o];
          }
        }
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
          }
        }
        bl_sub.assign(nbf * ks, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, ks, nbf, ao_slice.data(), bh_sub.data(), bl_sub.data(), 1.0,
                         0.0, plan);
        for (std::size_t c = 0; c < ks; ++c) {
          const std::size_t o = orbs_s[c];
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            cot.bar_l_occ[nu * n_occ + o] += bl_sub[nu * ks + c];
          }
        }
        tensor::cpu_gemm('N', 'T', nbf, nbf, ks, bh_sub.data(), l_sub.data(), bar_s_mat.data(), 1.0,
                         0.0, plan);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            cot.bar_3c_ao_extra[(mu * nbf + nu) * naux + s] += bar_s_mat[mu * nbf + nu];
          }
        }
        flops_acc += 4 * nbf * nbf * ks;
      }
    }
  }
}

/** Precomputed converged Stage 4 forward intermediates for exact reverse-mode CCSD VJP. */
struct SparseCcsdForwardCache {
  bool t1_nonzero{false};
  std::vector<double> bt_oo;   // [naux, oo]
  std::vector<double> bt_vo;   // [naux, ov]
  std::vector<double> l_bra;   // [n_mo, n_mo]
  std::vector<double> l_ket;   // [n_mo, n_mo]
  std::vector<double> f_t;     // [n_mo, n_mo]
  std::vector<double> c2_vec;  // [naux]
  std::vector<double> df_oo;   // [oo]
  std::vector<double> f_oo;    // [oo]
  std::vector<double> r1;      // [ov]
  std::vector<std::vector<double>> x_pair_ij;
  std::vector<std::vector<double>> x_pair_ji;
  std::vector<std::vector<double>> x_k_vir;           // [n_occ][naux * n_vir]
  std::vector<std::vector<double>> f_vv_pairs;        // [n_pairs][r * r]
  std::vector<std::vector<double>> xa_q;              // [n_pairs][naux * r]
  std::vector<std::vector<double>> xb_q;              // [n_pairs][naux * r]
  std::vector<std::vector<double>> bvo_q_i;           // [n_pairs][naux * r]
  std::vector<std::vector<double>> bvo_q_j;           // [n_pairs][naux * r]
  std::vector<std::vector<double>> r2_pno;            // [n_pairs][r * r]
  std::vector<std::vector<double>> bt_vv_p;           // [n_pairs][m_aux * r * r]
  std::vector<std::vector<std::size_t>> dress_act_k;  // [n_pairs]
  std::vector<std::vector<double>> b_ov_loc_kq;       // [n_pairs][m_aux * nk * r]
  std::uint64_t cuda_btvv_generation{0};
};

SparseCcsdForwardCache build_ccsd_forward_cache(const SparseReverseState& st,
                                                const SparseDlpnoOptions& options,
                                                std::size_t& flops_acc) {
  namespace sparse_aot = generativeqc::cc::smooth_sparse_cc_aot;
  const auto& ref = *st.ref;
  const auto& plan = options.linalg_plan;
  const auto& pairs = *st.pairs;
  const std::size_t n_pairs = pairs.size();
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_mo = st.n_mo;
  const std::size_t nbf = st.nbf;
  const std::size_t naux = st.naux;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;
  const auto& t1 = *st.t1;
  const auto& b_oo = *st.b_oo;
  const auto& b_ov = *st.b_ov;
  const auto& b_vv = *st.b_vv;
  const auto& b_ov_by_occ = *st.b_ov_by_occ;
  const auto& h_eff = *st.h_eff;

  auto pair_cc_weight = [&](const SparsePair& sp) noexcept -> double {
    return (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp.w_cc_pair;
  };
  auto build_coupled_t2 = [&](const SparsePair& sp, std::vector<double>& out) {
    const std::size_t r = sp.r_pno;
    out.assign(r * r, 0.0);
    const double w_p = pair_cc_weight(sp);
    if (r == 0 || w_p <= 0.0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = w_p * sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          out[a * r + b] = wa * sp.w_pno[b] * sp.t2_pno[a * r + b];
        }
      }
    } else {
      for (std::size_t idx = 0; idx < r * r; ++idx) out[idx] = w_p * sp.t2_pno[idx];
    }
  };
  auto build_self_weighted_t2 = [&](const SparsePair& sp, std::vector<double>& out) {
    const std::size_t r = sp.r_pno;
    out.assign(r * r, 0.0);
    if (r == 0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          out[a * r + b] = wa * sp.w_pno[b] * sp.t2_pno[a * r + b];
        }
      }
    } else {
      out = sp.t2_pno;
    }
  };

  SparseCcsdForwardCache c{};
  double max_t1 = 0.0;
  for (double v : t1) max_t1 = std::max(max_t1, std::abs(v));
  c.t1_nonzero = max_t1 > 1.0e-15;

  std::vector<double> aot_arena;

  // Step 4.1: bt_oo, bt_vo, f_t.
  c.bt_oo = b_oo;
  if (c.t1_nonzero) {
    tensor::cpu_gemm('N', 'T', naux * n_occ, n_occ, n_vir, b_ov.data(), t1.data(), c.bt_oo.data(),
                     1.0, 1.0, plan);
    flops_acc += 2 * naux * oo * n_vir;
  }
  c.bt_vo.assign(naux * ov, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    double* bvo_p = c.bt_vo.data() + p * ov;
    const double* bov_p = b_ov.data() + p * ov;
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t i = 0; i < n_occ; ++i) bvo_p[a * n_occ + i] = bov_p[i * n_vir + a];
    }
    if (c.t1_nonzero) {
      tensor::cpu_gemm('N', 'T', n_vir, n_occ, n_vir, b_vv.data() + p * vv, t1.data(), bvo_p, 1.0,
                       1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, n_occ, n_occ, t1.data(), c.bt_oo.data() + p * oo, bvo_p,
                       -1.0, 1.0, plan);
    }
  }
  c.l_bra.assign(n_mo * n_mo, 0.0);
  c.l_ket.assign(n_mo * n_mo, 0.0);
  c.f_t.assign(n_mo * n_mo, 0.0);
  for (std::size_t r = 0; r < n_mo; ++r) {
    c.l_bra[r * n_mo + r] = 1.0;
    c.l_ket[r * n_mo + r] = 1.0;
  }
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      c.l_bra[i * n_mo + (n_occ + a)] = -t1[i * n_vir + a];
      c.l_ket[(n_occ + a) * n_mo + i] = t1[i * n_vir + a];
    }
  }
  std::vector<double> tmp_mo(n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, h_eff.data(), c.l_ket.data(), tmp_mo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), tmp_mo.data(), c.f_t.data(), 1.0,
                   0.0, plan);
  c.c2_vec.assign(naux, 0.0);
  std::vector<double> bt_col_o(n_mo * n_occ, 0.0), bt_row_o(n_occ * n_mo, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double* boo = c.bt_oo.data() + p * oo;
    const double* bov = b_ov.data() + p * ov;
    const double* bvo = c.bt_vo.data() + p * ov;
    double tr_oo = 0.0;
    for (std::size_t k = 0; k < n_occ; ++k) tr_oo += boo[k * n_occ + k];
    const double c2 = 2.0 * tr_oo;
    c.c2_vec[p] = c2;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double v = boo[i * n_occ + j];
        c.f_t[i * n_mo + j] += c2 * v;
        bt_col_o[i * n_occ + j] = v;
        bt_row_o[i * n_mo + j] = v;
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double v_ov = bov[i * n_vir + a];
        const double v_vo = bvo[a * n_occ + i];
        c.f_t[i * n_mo + (n_occ + a)] += c2 * v_ov;
        c.f_t[(n_occ + a) * n_mo + i] += c2 * v_vo;
        bt_row_o[i * n_mo + (n_occ + a)] = v_ov;
        bt_col_o[(n_occ + a) * n_occ + i] = v_vo;
      }
    }
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_occ, bt_col_o.data(), bt_row_o.data(), c.f_t.data(),
                     -1.0, 1.0, plan);
  }
  std::vector<double> j_vv(vv, 0.0);
  tensor::cpu_gemv('T', naux, vv, b_vv.data(), c.c2_vec.data(), j_vv.data(), 1.0, 0.0, plan);
  if (c.t1_nonzero) {
    std::vector<double> j_ov(ov, 0.0);
    tensor::cpu_gemv('T', naux, ov, b_ov.data(), c.c2_vec.data(), j_ov.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, t1.data(), j_ov.data(), j_vv.data(), -1.0, 1.0,
                     plan);
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      c.f_t[(n_occ + a) * n_mo + (n_occ + b)] += j_vv[a * n_vir + b];
    }
  }

  // Step 4.2: x_pair_ij, x_pair_ji.
  c.x_pair_ij.resize(n_pairs);
  c.x_pair_ji.resize(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || pair_cc_weight(sp) <= 0.0) continue;
    std::vector<double> t_c;
    build_coupled_t2(sp, t_c);
    std::vector<double> bq(naux * r, 0.0);
    tensor::cpu_gemm('N', 'N', naux, r, n_vir, b_ov_by_occ[sp.j].data(), sp.q_pno.data(), bq.data(),
                     1.0, 0.0, plan);
    const std::size_t req_x = sparse_aot::sparse_cc_pair_x_block_arena_elements(naux, 1, r, 1);
    ensure_arena(aot_arena, req_x);
    const auto x_out = sparse_aot::run_sparse_cc_pair_x_block_cpu(
        naux, 1, r, 1,
        sparse_aot::sparse_cc_pair_x_block_Inputs{.b_ov_q = bq.data(), .t_c = t_c.data()},
        aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
    c.x_pair_ij[pid].assign(x_out.x_dir, x_out.x_dir + naux * r);
    if (sp.i != sp.j) {
      tensor::cpu_gemm('N', 'N', naux, r, n_vir, b_ov_by_occ[sp.i].data(), sp.q_pno.data(),
                       bq.data(), 1.0, 0.0, plan);
      const auto x_out_ji = sparse_aot::run_sparse_cc_pair_x_block_cpu(
          naux, 1, r, 1,
          sparse_aot::sparse_cc_pair_x_block_Inputs{.b_ov_q = bq.data(), .t_c = t_c.data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      c.x_pair_ji[pid].assign(x_out_ji.x_rev, x_out_ji.x_rev + naux * r);
    }
  }

  // Step 4.3: r1, df_oo, f_oo, x_k_vir, f_vv_pairs, xa_q, xb_q.
  c.r1.assign(ov, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) c.r1[i * n_vir + a] = c.f_t[(n_occ + a) * n_mo + i];
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || pair_cc_weight(sp) <= 0.0) continue;
    std::vector<double> t_c;
    build_coupled_t2(sp, t_c);
    std::vector<double> u_ij(r * r, 0.0);
    for (std::size_t a = 0; a < r; ++a) {
      for (std::size_t b = 0; b < r; ++b) u_ij[a * r + b] = 2.0 * t_c[a * r + b] - t_c[b * r + a];
    }
    auto add_ft_u2 = [&](std::size_t occ_a, std::size_t occ_b, bool trans_u) {
      std::vector<double> f_b(n_vir, 0.0), fq(r, 0.0), ufq(r, 0.0), lifted(n_vir, 0.0);
      for (std::size_t b = 0; b < n_vir; ++b) f_b[b] = c.f_t[occ_b * n_mo + (n_occ + b)];
      tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), f_b.data(), fq.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv(trans_u ? 'T' : 'N', r, r, u_ij.data(), fq.data(), ufq.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), ufq.data(), lifted.data(), 1.0, 0.0, plan);
      for (std::size_t a = 0; a < n_vir; ++a) c.r1[occ_a * n_vir + a] += lifted[a];
    };
    add_ft_u2(sp.i, sp.j, false);
    if (sp.i != sp.j) add_ft_u2(sp.j, sp.i, true);
  }
  std::vector<double> f_t_vv(vv, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      f_t_vv[a * n_vir + b] = c.f_t[(n_occ + a) * n_mo + (n_occ + b)];
    }
  }
  c.f_vv_pairs.resize(n_pairs);
  c.xa_q.resize(n_pairs);
  c.xb_q.resize(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    c.f_vv_pairs[pid].assign(r * r, 0.0);
    std::vector<double> tmp_vr(n_vir * r, 0.0);
    tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, f_t_vv.data(), sp.q_pno.data(), tmp_vr.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', r, r, n_vir, sp.q_pno.data(), tmp_vr.data(),
                     c.f_vv_pairs[pid].data(), 1.0, 0.0, plan);
    c.xa_q[pid].assign(naux * r, 0.0);
    c.xb_q[pid].assign(naux * r, 0.0);
  }
  c.df_oo.assign(oo, 0.0);
  c.x_k_vir.assign(n_occ, std::vector<double>(naux * n_vir, 0.0));
  std::vector<double> bt_oo_k(naux * n_occ, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t l : (*st.cc_neighbors)[k]) {
      const std::size_t qid = (*st.cc_pair_lookup)[k * n_occ + l];
      if (qid == kInvalidPair) continue;
      const bool use_ij = (k <= l);
      const auto& x_blk = use_ij ? c.x_pair_ij[qid] : c.x_pair_ji[qid];
      if (x_blk.empty()) continue;
      tensor::cpu_gemm('N', 'T', naux, n_vir, pairs[qid].r_pno, x_blk.data(),
                       pairs[qid].q_pno.data(), c.x_k_vir[k].data(), 1.0, 1.0, plan);
    }
    for (std::size_t m = 0; m < n_occ; ++m) {
      double acc = 0.0;
      for (std::size_t u = 0; u < naux * n_vir; ++u) acc += b_ov_by_occ[m][u] * c.x_k_vir[k][u];
      c.df_oo[m * n_occ + k] = acc;
    }
    for (std::size_t p = 0; p < naux; ++p) {
      std::copy_n(c.bt_oo.data() + p * oo + k * n_occ, n_occ, bt_oo_k.data() + p * n_occ);
    }
    tensor::cpu_gemm('T', 'N', n_occ, n_vir, naux, bt_oo_k.data(), c.x_k_vir[k].data(), c.r1.data(),
                     -1.0, 1.0, plan);
    const std::size_t req_r1 =
        sparse_aot::sparse_cc_pair_r1_dress_arena_elements(naux, 1, n_vir, n_vir);
    ensure_arena(aot_arena, req_r1);
    const auto r1_out = sparse_aot::run_sparse_cc_pair_r1_dress_cpu(
        naux, 1, n_vir, n_vir,
        sparse_aot::sparse_cc_pair_r1_dress_Inputs{.bt_vv_pi = b_vv.data(),
                                                   .x_pno = c.x_k_vir[k].data()},
        aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
    for (std::size_t a = 0; a < n_vir; ++a) c.r1[k * n_vir + a] += r1_out.r1_i[a];

    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      std::vector<double> b_kp(naux * r, 0.0);
      tensor::cpu_gemm('N', 'N', naux, r, n_vir, b_ov_by_occ[k].data(), sp.q_pno.data(),
                       b_kp.data(), 1.0, 0.0, plan);
      const std::size_t req_fvv =
          sparse_aot::sparse_cc_pair_fvv_update_arena_elements(naux, 1, r, n_vir);
      ensure_arena(aot_arena, req_fvv);
      const auto fvv_out = sparse_aot::run_sparse_cc_pair_fvv_update_cpu(
          naux, 1, r, n_vir,
          sparse_aot::sparse_cc_pair_fvv_update_Inputs{
              .b_ov_kp = b_kp.data(), .s_qp = sp.q_pno.data(), .x_q = c.x_k_vir[k].data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      for (std::size_t idx = 0; idx < r * r; ++idx) c.f_vv_pairs[pid][idx] += fvv_out.dfvv_p[idx];
      if (k == sp.i || k == sp.j) {
        std::vector<double> x_proj(naux * r, 0.0);
        tensor::cpu_gemm('N', 'N', naux, r, n_vir, c.x_k_vir[k].data(), sp.q_pno.data(),
                         x_proj.data(), 1.0, 0.0, plan);
        if (k == sp.i) c.xa_q[pid] = x_proj;
        if (k == sp.j) c.xb_q[pid] = x_proj;
      }
    }
  }
  if (c.t1_nonzero) {
    tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_occ, c.df_oo.data(), t1.data(), c.r1.data(), -1.0,
                     1.0, plan);
  }
  c.f_oo.assign(oo, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c.f_oo[k * n_occ + i] = c.f_t[k * n_mo + i] + c.df_oo[k * n_occ + i];
    }
  }

  // Step 4.4a: dressed bt_vv_p + b_ov_loc_kq per pair, and 4.4b bvo_q_i/j.
  c.bt_vv_p.resize(n_pairs);
  c.dress_act_k.resize(n_pairs);
  c.b_ov_loc_kq.resize(n_pairs);
  c.bvo_q_i.resize(n_pairs);
  c.bvo_q_j.resize(n_pairs);
  c.r2_pno.resize(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t m = sp.fit.active_aux.size();
    if (r == 0) continue;
    c.r2_pno[pid].assign(r * r, 0.0);
    if (m > 0) {
      if (!c.t1_nonzero) {
        c.bt_vv_p[pid] = sp.b_vv_pno0;
      } else {
        std::vector<double> t1_q(n_occ * r, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, r, n_vir, t1.data(), sp.q_pno.data(), t1_q.data(), 1.0,
                         0.0, plan);
        std::vector<std::size_t> act_k;
        act_k.reserve(n_occ);
        for (std::size_t k = 0; k < n_occ; ++k) {
          double knorm = 0.0;
          for (std::size_t a = 0; a < r; ++a) knorm = std::max(knorm, std::abs(t1_q[k * r + a]));
          if (knorm > 1.0e-15) act_k.push_back(k);
        }
        c.dress_act_k[pid] = act_k;
        const std::size_t nk = act_k.size();
        if (nk == 0) {
          c.bt_vv_p[pid] = sp.b_vv_pno0;
        } else {
          std::vector<double> t1_act(nk * r, 0.0);
          for (std::size_t idx = 0; idx < nk; ++idx) {
            std::copy_n(t1_q.data() + act_k[idx] * r, r, t1_act.data() + idx * r);
          }
          c.b_ov_loc_kq[pid].assign(m * nk * r, 0.0);
          if (sp.fit.use_global_df) {
            std::vector<double> bov_k(nk * n_vir, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
              for (std::size_t idx = 0; idx < nk; ++idx) {
                std::copy_n(b_ov.data() + (p * n_occ + act_k[idx]) * n_vir, n_vir,
                            bov_k.data() + idx * n_vir);
              }
              tensor::cpu_gemm('N', 'N', nk, r, n_vir, bov_k.data(), sp.q_pno.data(),
                               c.b_ov_loc_kq[pid].data() + p * nk * r, 1.0, 0.0, plan);
            }
          } else {
            std::vector<double> c_pno(nbf * r, 0.0);
            tensor::cpu_gemm('N', 'N', nbf, r, n_vir, st.c_vir->data(), sp.q_pno.data(),
                             c_pno.data(), 1.0, 0.0, plan);
            std::vector<double> eov_raw(m * nk * r, 0.0);
            std::vector<double> ao_slice(nbf * nbf, 0.0), l_col(nbf, 0.0), h_mu(nbf, 0.0);
            for (std::size_t q = 0; q < m; ++q) {
              const std::size_t s = sp.fit.active_aux[q];
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                for (std::size_t nu = 0; nu < nbf; ++nu) {
                  ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
                }
              }
              for (std::size_t idx = 0; idx < nk; ++idx) {
                const std::size_t ko = act_k[idx];
                for (std::size_t nu = 0; nu < nbf; ++nu) l_col[nu] = (*st.l_occ)[nu * n_occ + ko];
                tensor::cpu_gemv('N', nbf, nbf, ao_slice.data(), l_col.data(), h_mu.data(), 1.0,
                                 0.0, plan);
                tensor::cpu_gemv('T', nbf, r, c_pno.data(), h_mu.data(),
                                 eov_raw.data() + (q * nk + idx) * r, 1.0, 0.0, plan);
              }
            }
            const double* l_ptr =
                sp.fit.use_ref_w_metric ? ref.w_metric.data() : sp.fit.l_fit.data();
            tensor::cpu_gemm('N', 'N', m, nk * r, m, l_ptr, eov_raw.data(),
                             c.b_ov_loc_kq[pid].data(), 1.0, 0.0, plan);
          }
          const std::size_t req_dr =
              sparse_aot::sparse_cc_pair_dress_bvv_arena_elements(m, nk, r, 1);
          ensure_arena(aot_arena, req_dr);
          const auto dr_out = sparse_aot::run_sparse_cc_pair_dress_bvv_cpu(
              m, nk, r, 1,
              sparse_aot::sparse_cc_pair_dress_bvv_Inputs{.b_ov_q = c.b_ov_loc_kq[pid].data(),
                                                          .b_vv0 = sp.b_vv_pno0.data(),
                                                          .t1_q = t1_act.data()},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          c.bt_vv_p[pid].assign(dr_out.bt_vv, dr_out.bt_vv + m * r * r);
        }
      }
      // PP ladder into r2_pno
      std::vector<double> t2_self;
      build_self_weighted_t2(sp, t2_self);
      const std::size_t req_pp = sparse_aot::sparse_cc_pair_pp_ladder_arena_elements(m, 1, r, 1);
      ensure_arena(aot_arena, req_pp);
      const auto pp_out = sparse_aot::run_sparse_cc_pair_pp_ladder_cpu(
          m, 1, r, 1,
          sparse_aot::sparse_cc_pair_pp_ladder_Inputs{.bt_vv = c.bt_vv_p[pid].data(),
                                                      .t2 = t2_self.data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      for (std::size_t idx = 0; idx < r * r; ++idx) c.r2_pno[pid][idx] += pp_out.r_pp[idx];
    }

    // 4.4b: bvo_q_i/j
    std::vector<double> vi(naux * n_vir, 0.0), vj(naux * n_vir, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bvo_p = c.bt_vo.data() + p * ov;
      for (std::size_t a = 0; a < n_vir; ++a) {
        vi[p * n_vir + a] = bvo_p[a * n_occ + sp.i];
        if (sp.i != sp.j) vj[p * n_vir + a] = bvo_p[a * n_occ + sp.j];
      }
    }
    c.bvo_q_i[pid].assign(naux * r, 0.0);
    tensor::cpu_gemm('N', 'N', naux, r, n_vir, vi.data(), sp.q_pno.data(), c.bvo_q_i[pid].data(),
                     1.0, 0.0, plan);
    if (sp.i == sp.j) {
      c.bvo_q_j[pid] = c.bvo_q_i[pid];
      tensor::cpu_gemm('T', 'N', r, r, naux, c.bvo_q_i[pid].data(), c.bvo_q_i[pid].data(),
                       c.r2_pno[pid].data(), 1.0, 1.0, plan);
    } else {
      c.bvo_q_j[pid].assign(naux * r, 0.0);
      tensor::cpu_gemm('N', 'N', naux, r, n_vir, vj.data(), sp.q_pno.data(), c.bvo_q_j[pid].data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', r, r, naux, c.bvo_q_i[pid].data(), c.bvo_q_j[pid].data(),
                       c.r2_pno[pid].data(), 1.0, 1.0, plan);
    }
  }

  // Note: r2_pno is needed for w_pno derivative in Step 4.5! Complete 4.4c, 4.4d, 4.4e into
  // c.r2_pno.
  auto compute_pno_overlap = [&](std::size_t p1, std::size_t p2) {
    const std::size_t r1 = pairs[p1].r_pno;
    const std::size_t r2 = pairs[p2].r_pno;
    std::vector<double> s(r1 * r2, 0.0);
    if (p1 == p2) {
      for (std::size_t a = 0; a < r1; ++a) s[a * r1 + a] = 1.0;
    } else if (r1 > 0 && r2 > 0) {
      tensor::cpu_gemm('T', 'N', r1, r2, n_vir, pairs[p1].q_pno.data(), pairs[p2].q_pno.data(),
                       s.data(), 1.0, 0.0, plan);
    }
    return s;
  };

  // 4.4c: W_oooo
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || (*st.overlapping_pairs)[pid].empty()) continue;
    std::vector<std::size_t> occ_pos(n_occ, kInvalidPair);
    std::vector<std::size_t> occ_list;
    for (std::size_t qid : (*st.overlapping_pairs)[pid]) {
      const auto& sq = pairs[qid];
      if (sq.r_pno == 0 || pair_cc_weight(sq) <= 0.0) continue;
      if (occ_pos[sq.i] == kInvalidPair) {
        occ_pos[sq.i] = occ_list.size();
        occ_list.push_back(sq.i);
      }
      if (occ_pos[sq.j] == kInvalidPair) {
        occ_pos[sq.j] = occ_list.size();
        occ_list.push_back(sq.j);
      }
    }
    const std::size_t n_loc_occ = occ_list.size();
    if (n_loc_occ == 0) continue;
    std::vector<double> b_in(n_loc_occ * naux * n_vir, 0.0);
    for (std::size_t idx = 0; idx < n_loc_occ; ++idx) {
      const std::size_t k = occ_list[idx];
      for (std::size_t p = 0; p < naux; ++p) {
        std::copy_n(b_ov.data() + (p * n_occ + k) * n_vir, n_vir,
                    b_in.data() + (idx * naux + p) * n_vir);
      }
    }
    std::vector<double> b_kq(n_loc_occ * naux * r, 0.0), b_kqt(n_loc_occ * naux * r, 0.0);
    tensor::cpu_gemm('N', 'N', n_loc_occ * naux, r, n_vir, b_in.data(), sp.q_pno.data(),
                     b_kq.data(), 1.0, 0.0, plan);
    std::vector<double> t2_self;
    build_self_weighted_t2(sp, t2_self);
    tensor::cpu_gemm('N', 'N', n_loc_occ * naux, r, r, b_kq.data(), t2_self.data(), b_kqt.data(),
                     1.0, 0.0, plan);
    auto eval_w = [&](std::size_t k, std::size_t l) {
      double w = 0.0;
      for (std::size_t p = 0; p < naux; ++p) {
        const double* boo = c.bt_oo.data() + p * oo;
        w += boo[k * n_occ + sp.i] * boo[l * n_occ + sp.j];
      }
      const double* lhs = b_kqt.data() + occ_pos[k] * naux * r;
      const double* rhs = b_kq.data() + occ_pos[l] * naux * r;
      for (std::size_t u = 0; u < naux * r; ++u) w += lhs[u] * rhs[u];
      return w;
    };
    for (std::size_t qid : (*st.overlapping_pairs)[pid]) {
      const auto& sq = pairs[qid];
      const std::size_t rq = sq.r_pno;
      if (rq == 0 || pair_cc_weight(sq) <= 0.0) continue;
      const auto s_pq = compute_pno_overlap(pid, qid);
      std::vector<double> sq_tc;
      build_coupled_t2(sq, sq_tc);
      const double w_kl = eval_w(sq.i, sq.j);
      const std::size_t req_tr =
          sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
      ensure_arena(aot_arena, req_tr);
      if (std::abs(w_kl) > 1.0e-16) {
        const auto tr = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_tc.data(),
                                                                .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t idx = 0; idx < r * r; ++idx) c.r2_pno[pid][idx] += w_kl * tr.y_p[idx];
      }
      if (sq.i != sq.j) {
        const double w_lk = eval_w(sq.j, sq.i);
        if (std::abs(w_lk) > 1.0e-16) {
          std::vector<double> sq_tc_t(rq * rq, 0.0);
          for (std::size_t a = 0; a < rq; ++a) {
            for (std::size_t b = 0; b < rq; ++b) sq_tc_t[a * rq + b] = sq_tc[b * rq + a];
          }
          const auto tr = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
              1, 1, r, rq,
              sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_tc_t.data(),
                                                                  .s_pq = s_pq.data()},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          for (std::size_t idx = 0; idx < r * r; ++idx) c.r2_pno[pid][idx] += w_lk * tr.y_p[idx];
        }
      }
    }
  }

  // 4.4d + 4.4e into h_ij / h_ji -> c.r2_pno.
  std::vector<std::vector<double>> h_ij(n_pairs), h_ji(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    h_ij[pid].assign(r * r, 0.0);
    if (sp.i != sp.j) h_ji[pid].assign(r * r, 0.0);
    std::vector<double> t2_self;
    build_self_weighted_t2(sp, t2_self);
    tensor::cpu_gemm('N', 'N', r, r, r, c.f_vv_pairs[pid].data(), t2_self.data(), h_ij[pid].data(),
                     1.0, 1.0, plan);
    if (sp.i != sp.j) {
      tensor::cpu_gemm('N', 'T', r, r, r, c.f_vv_pairs[pid].data(), t2_self.data(),
                       h_ji[pid].data(), 1.0, 1.0, plan);
    }
    auto add_foo = [&](std::size_t occ_a, std::size_t occ_b, std::vector<double>& h_dst) {
      for (std::size_t k : (*st.cc_neighbors)[occ_b]) {
        const double fki = c.f_oo[k * n_occ + occ_a];
        if (std::abs(fki) <= 1.0e-16) continue;
        const std::size_t qid = (*st.cc_pair_lookup)[k * n_occ + occ_b];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t rq = sq.r_pno;
        if (rq == 0 || pair_cc_weight(sq) <= 0.0) continue;
        const auto s_pq = compute_pno_overlap(pid, qid);
        std::vector<double> sq_tc;
        build_coupled_t2(sq, sq_tc);
        std::vector<double> sq_dir(rq * rq, 0.0);
        if (k <= occ_b) {
          sq_dir = std::move(sq_tc);
        } else {
          for (std::size_t a = 0; a < rq; ++a) {
            for (std::size_t b = 0; b < rq; ++b) sq_dir[a * rq + b] = sq_tc[b * rq + a];
          }
        }
        const std::size_t req_tr =
            sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_tr);
        const auto tr = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_dir.data(),
                                                                .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t idx = 0; idx < r * r; ++idx) h_dst[idx] -= fki * tr.y_p[idx];
      }
    };
    add_foo(sp.i, sp.j, h_ij[pid]);
    if (sp.i != sp.j) add_foo(sp.j, sp.i, h_ji[pid]);
    const std::size_t req_cr =
        sparse_aot::sparse_cc_pair_coulomb_ring_arena_elements(naux, 1, r, 1);
    ensure_arena(aot_arena, req_cr);
    const auto cr_ij = sparse_aot::run_sparse_cc_pair_coulomb_ring_cpu(
        naux, 1, r, 1,
        sparse_aot::sparse_cc_pair_coulomb_ring_Inputs{
            .bvo_q = c.bvo_q_j[pid].data(), .xa_q = c.xa_q[pid].data(), .xb_q = c.xb_q[pid].data()},
        aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
    for (std::size_t idx = 0; idx < r * r; ++idx) h_ij[pid][idx] += cr_ij.h_coul[idx];
    if (sp.i != sp.j) {
      const auto cr_ji = sparse_aot::run_sparse_cc_pair_coulomb_ring_cpu(
          naux, 1, r, 1,
          sparse_aot::sparse_cc_pair_coulomb_ring_Inputs{.bvo_q = c.bvo_q_i[pid].data(),
                                                         .xa_q = c.xb_q[pid].data(),
                                                         .xb_q = c.xa_q[pid].data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      for (std::size_t idx = 0; idx < r * r; ++idx) h_ji[pid][idx] += cr_ji.h_coul[idx];
    }
  }
  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& j_list = (*st.two_hop_neighbors)[k];
    const std::size_t nj = j_list.size();
    if (nj == 0) continue;
    std::vector<std::size_t> j_slot(n_occ, kInvalidPair);
    for (std::size_t s = 0; s < nj; ++s) j_slot[j_list[s]] = s;
    std::vector<std::vector<double>> w1_ex_j(nj, std::vector<double>(vv, 0.0));
    std::vector<std::vector<double>> w2_j(nj, std::vector<double>(vv, 0.0));
    std::vector<double> k_kl(vv, 0.0);
    for (std::size_t l = 0; l < n_occ; ++l) {
      bool any_jl = false;
      for (std::size_t j : (*st.cc_neighbors)[l]) {
        if (j_slot[j] != kInvalidPair) {
          any_jl = true;
          break;
        }
      }
      if (!any_jl) continue;
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, naux, b_ov_by_occ[l].data(), b_ov_by_occ[k].data(),
                       k_kl.data(), 1.0, 0.0, plan);
      for (std::size_t j : (*st.cc_neighbors)[l]) {
        const std::size_t s = j_slot[j];
        if (s == kInvalidPair) continue;
        const std::size_t qid = (*st.cc_pair_lookup)[j * n_occ + l];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t rl = sq.r_pno;
        if (rl == 0 || pair_cc_weight(sq) <= 0.0) continue;
        std::vector<double> kq(n_vir * rl, 0.0), sq_tc;
        build_coupled_t2(sq, sq_tc);
        tensor::cpu_gemm('N', 'N', n_vir, rl, n_vir, k_kl.data(), sq.q_pno.data(), kq.data(), 1.0,
                         0.0, plan);
        const char tr_w1 = (j <= l) ? 'T' : 'N';
        const char tr_w2 = (j <= l) ? 'N' : 'T';
        std::vector<double> e1(n_vir * rl, 0.0), e2(n_vir * rl, 0.0);
        tensor::cpu_gemm('N', tr_w1, n_vir, rl, rl, kq.data(), sq_tc.data(), e1.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', tr_w2, n_vir, rl, rl, kq.data(), sq_tc.data(), e2.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, rl, e1.data(), sq.q_pno.data(), w1_ex_j[s].data(),
                         -0.5, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, rl, e2.data(), sq.q_pno.data(), w2_j[s].data(),
                         -0.5, 1.0, plan);
      }
    }
    std::vector<double> m_kj(naux, 0.0), g_bc(vv, 0.0), m_ov(ov, 0.0);
    for (std::size_t s = 0; s < nj; ++s) {
      const std::size_t j = j_list[s];
      for (std::size_t p = 0; p < naux; ++p) m_kj[p] = c.bt_oo[p * oo + k * n_occ + j];
      tensor::cpu_gemv('T', naux, vv, b_vv.data(), m_kj.data(), g_bc.data(), 1.0, 0.0, plan);
      if (c.t1_nonzero) {
        tensor::cpu_gemv('T', naux, ov, b_ov.data(), m_kj.data(), m_ov.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, t1.data(), m_ov.data(), g_bc.data(), -1.0,
                         1.0, plan);
      }
      for (std::size_t cc = 0; cc < n_vir; ++cc) {
        for (std::size_t b = 0; b < n_vir; ++b) w2_j[s][cc * n_vir + b] += g_bc[b * n_vir + cc];
      }
      for (std::size_t i : (*st.cc_neighbors)[j]) {
        const std::size_t pid_ik = (*st.cc_pair_lookup)[i * n_occ + k];
        const std::size_t pid_ij = (*st.cc_pair_lookup)[i * n_occ + j];
        if (pid_ik == kInvalidPair || pid_ij == kInvalidPair) continue;
        const auto& sp_ij = pairs[pid_ij];
        const auto& sp_ik = pairs[pid_ik];
        const std::size_t r_ij = sp_ij.r_pno, r_ik = sp_ik.r_pno;
        if (r_ij == 0 || r_ik == 0 || pair_cc_weight(sp_ik) <= 0.0) continue;
        std::vector<double> tmp_vr(n_vir * r_ij, 0.0), w1_p(r_ik * r_ij, 0.0),
            w2_p(r_ik * r_ij, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, r_ij, n_vir, w1_ex_j[s].data(), sp_ij.q_pno.data(),
                         tmp_vr.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', r_ik, r_ij, n_vir, sp_ik.q_pno.data(), tmp_vr.data(),
                         w1_p.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, r_ij, n_vir, w2_j[s].data(), sp_ij.q_pno.data(),
                         tmp_vr.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', r_ik, r_ij, n_vir, sp_ik.q_pno.data(), tmp_vr.data(),
                         w2_p.data(), 1.0, 0.0, plan);
        const auto s_ij_ik = compute_pno_overlap(pid_ij, pid_ik);
        std::vector<double> tc_ik, t_ik(r_ik * r_ik, 0.0);
        build_coupled_t2(sp_ik, tc_ik);
        for (std::size_t a = 0; a < r_ik; ++a) {
          for (std::size_t cc = 0; cc < r_ik; ++cc) {
            t_ik[a * r_ik + cc] = (i <= k) ? tc_ik[a * r_ik + cc] : tc_ik[cc * r_ik + a];
          }
        }
        const std::size_t req_ex =
            sparse_aot::sparse_cc_pair_exchange_ring_arena_elements(1, 1, r_ij, r_ik);
        ensure_arena(aot_arena, req_ex);
        const auto ex_out = sparse_aot::run_sparse_cc_pair_exchange_ring_cpu(
            1, 1, r_ij, r_ik,
            sparse_aot::sparse_cc_pair_exchange_ring_Inputs{.s_pq = s_ij_ik.data(),
                                                            .t_q = t_ik.data(),
                                                            .w1_qp = w1_p.data(),
                                                            .w2_qp = w2_p.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        auto& h_dst_ij = (i <= j) ? h_ij[pid_ij] : h_ji[pid_ij];
        auto& h_dst_ji = (j <= i) ? h_ij[pid_ij] : h_ji[pid_ij];
        for (std::size_t idx = 0; idx < r_ij * r_ij; ++idx) {
          h_dst_ij[idx] += ex_out.h_ij[idx];
          h_dst_ji[idx] += ex_out.h_ji[idx];
        }
      }
    }
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    if (sp.i == sp.j) {
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          c.r2_pno[pid][a * r + b] += h_ij[pid][a * r + b] + h_ij[pid][b * r + a];
        }
      }
    } else {
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          c.r2_pno[pid][a * r + b] += h_ij[pid][a * r + b] + h_ji[pid][b * r + a];
        }
      }
    }
  }
  {
    static std::atomic<std::uint64_t> g_sparse_force_btvv_gen{0x2000000000000000ULL};
    c.cuda_btvv_generation = g_sparse_force_btvv_gen.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  return c;
}

/** Exact compiler-owned reverse-mode VJP of ONE Stage 4 sparse CCSD residual evaluation
 *  using all 8 smooth_sparse_cc_aot::run_sparse_cc_pair_*_vjp_cpu kernels! */
void eval_sparse_ccsd_residual_vjp(const SparseReverseState& st, const SparseDlpnoOptions& options,
                                   const SparseCcsdForwardCache& c,
                                   const std::vector<double>& bar_r1_in,
                                   const std::vector<std::vector<double>>& bar_r2_in,
                                   bool need_integral_vjp, std::vector<double>& bar_t1_out,
                                   std::vector<std::vector<double>>& bar_t2_out,
                                   SparseCcsdAdjointOut* pno_adj_out,
                                   SparseOrbitalDomainCotangents* cot_out, std::size_t& flops_acc
#if GENERATIVEQC_HAS_CUDA
                                   ,
                                   SparseCudaTelemetry* rev_cuda_tel = nullptr
#endif
) {
  namespace sparse_aot = generativeqc::cc::smooth_sparse_cc_aot;
  const auto& ref = *st.ref;
  const auto& plan = options.linalg_plan;
  const auto& pairs = *st.pairs;
  const std::size_t n_pairs = pairs.size();
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_mo = st.n_mo;
  const std::size_t nbf = st.nbf;
  const std::size_t naux = st.naux;
  const std::size_t n_atoms = st.n_atoms;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;
  const auto& t1 = *st.t1;
  const auto& b_ov = *st.b_ov;
  const auto& b_vv = *st.b_vv;
  const auto& b_ov_by_occ = *st.b_ov_by_occ;
  const auto& h_eff = *st.h_eff;

  auto pair_cc_weight = [&](const SparsePair& sp) noexcept -> double {
    return (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp.w_cc_pair;
  };
  auto build_coupled_t2 = [&](const SparsePair& sp, std::vector<double>& out) {
    const std::size_t r = sp.r_pno;
    out.assign(r * r, 0.0);
    const double w_p = pair_cc_weight(sp);
    if (r == 0 || w_p <= 0.0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = w_p * sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          out[a * r + b] = wa * sp.w_pno[b] * sp.t2_pno[a * r + b];
        }
      }
    } else {
      for (std::size_t idx = 0; idx < r * r; ++idx) out[idx] = w_p * sp.t2_pno[idx];
    }
  };
  auto build_self_weighted_t2 = [&](const SparsePair& sp, std::vector<double>& out) {
    const std::size_t r = sp.r_pno;
    out.assign(r * r, 0.0);
    if (r == 0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          out[a * r + b] = wa * sp.w_pno[b] * sp.t2_pno[a * r + b];
        }
      }
    } else {
      out = sp.t2_pno;
    }
  };
  auto compute_pno_overlap = [&](std::size_t p1, std::size_t p2) {
    const std::size_t r1 = pairs[p1].r_pno;
    const std::size_t r2 = pairs[p2].r_pno;
    std::vector<double> s(r1 * r2, 0.0);
    if (p1 == p2) {
      for (std::size_t a = 0; a < r1; ++a) s[a * r1 + a] = 1.0;
    } else if (r1 > 0 && r2 > 0) {
      tensor::cpu_gemm('T', 'N', r1, r2, n_vir, pairs[p1].q_pno.data(), pairs[p2].q_pno.data(),
                       s.data(), 1.0, 0.0, plan);
    }
    return s;
  };
  auto accum_bar_s_pq = [&](std::size_t p1, std::size_t p2, const double* bar_s) {
    if (!need_integral_vjp || p1 == p2) return;
    const std::size_t r1 = pairs[p1].r_pno;
    const std::size_t r2 = pairs[p2].r_pno;
    tensor::cpu_gemm('N', 'T', n_vir, r1, r2, pairs[p2].q_pno.data(), bar_s,
                     pno_adj_out->bar_q_pno[p1].data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('N', 'N', n_vir, r2, r1, pairs[p1].q_pno.data(), bar_s,
                     pno_adj_out->bar_q_pno[p2].data(), 1.0, 1.0, plan);
    flops_acc += 4 * n_vir * r1 * r2;
  };
  auto accum_bar_tc = [&](std::size_t pid, const double* bar_tc, bool transposed = false) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const double w_p = pair_cc_weight(sp);
    if (r == 0 || w_p <= 0.0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      double bw_cc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          const double wb = sp.w_pno[b];
          const double btc = transposed ? bar_tc[b * r + a] : bar_tc[a * r + b];
          const double t2v = sp.t2_pno[a * r + b];
          bar_t2_out[pid][a * r + b] += w_p * wa * wb * btc;
          if (need_integral_vjp) {
            bw_cc += wa * wb * t2v * btc;
            pno_adj_out->bar_w_pno[pid][a] += w_p * wb * t2v * btc;
            pno_adj_out->bar_w_pno[pid][b] += w_p * wa * t2v * btc;
          }
        }
      }
      if (need_integral_vjp) pno_adj_out->bar_w_cc_pair[pid] += bw_cc;
    } else {
      double bw_cc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          const double btc = transposed ? bar_tc[b * r + a] : bar_tc[a * r + b];
          bar_t2_out[pid][a * r + b] += w_p * btc;
          if (need_integral_vjp && options.mode != SmoothPnoMode::FullCanonical) {
            bw_cc += sp.t2_pno[a * r + b] * btc;
          }
        }
      }
      if (need_integral_vjp && options.mode != SmoothPnoMode::FullCanonical) {
        pno_adj_out->bar_w_cc_pair[pid] += bw_cc;
      }
    }
  };
  auto accum_bar_t2_self = [&](std::size_t pid, const double* bar_ts) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          const double wb = sp.w_pno[b];
          const double bts = bar_ts[a * r + b];
          const double t2v = sp.t2_pno[a * r + b];
          bar_t2_out[pid][a * r + b] += wa * wb * bts;
          if (need_integral_vjp) {
            pno_adj_out->bar_w_pno[pid][a] += wb * t2v * bts;
            pno_adj_out->bar_w_pno[pid][b] += wa * t2v * bts;
          }
        }
      }
    } else {
      for (std::size_t idx = 0; idx < r * r; ++idx) bar_t2_out[pid][idx] += bar_ts[idx];
    }
  };

  bar_t1_out.assign(ov, 0.0);
  bar_t2_out.resize(n_pairs);
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    bar_t2_out[pid].assign(pairs[pid].r_pno * pairs[pid].r_pno, 0.0);
  }

  std::vector<double> aot_arena;

  // Cotangents for Stage 4 intermediates:
  std::vector<double> bar_bt_oo(naux * oo, 0.0);
  std::vector<double> bar_bt_vo(naux * ov, 0.0);
  std::vector<double> bar_f_t(n_mo * n_mo, 0.0);
  std::vector<double> bar_f_oo(oo, 0.0);
  std::vector<double> bar_df_oo(oo, 0.0);
  std::vector<std::vector<double>> bar_f_vv_pairs(n_pairs);
  std::vector<std::vector<double>> bar_xa_q(n_pairs), bar_xb_q(n_pairs);
  std::vector<std::vector<double>> bar_bvo_q_i(n_pairs), bar_bvo_q_j(n_pairs);
  std::vector<std::vector<double>> bar_x_pair_ij(n_pairs), bar_x_pair_ji(n_pairs);
  std::vector<std::vector<double>> bar_x_k_vir(n_occ, std::vector<double>(naux * n_vir, 0.0));
  std::vector<std::vector<double>> bar_h_ij(n_pairs), bar_h_ji(n_pairs);

  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    bar_f_vv_pairs[pid].assign(r * r, 0.0);
    bar_xa_q[pid].assign(naux * r, 0.0);
    bar_xb_q[pid].assign(naux * r, 0.0);
    bar_bvo_q_i[pid].assign(naux * r, 0.0);
    bar_bvo_q_j[pid].assign(naux * r, 0.0);
    bar_x_pair_ij[pid].assign(naux * r, 0.0);
    if (sp.i != sp.j) bar_x_pair_ji[pid].assign(naux * r, 0.0);

    // Reverse symmetrization: r2[pid] += h_ij + h_ji^T (or h_ij + h_ij^T for i==j).
    bar_h_ij[pid].assign(r * r, 0.0);
    if (sp.i == sp.j) {
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          bar_h_ij[pid][a * r + b] = bar_r2_in[pid][a * r + b] + bar_r2_in[pid][b * r + a];
        }
      }
    } else {
      bar_h_ji[pid].assign(r * r, 0.0);
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          bar_h_ij[pid][a * r + b] = bar_r2_in[pid][a * r + b];
          bar_h_ji[pid][b * r + a] = bar_r2_in[pid][a * r + b];
        }
      }
    }
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.4e: Exchange W1_ex & W2 ring via run_sparse_cc_pair_exchange_ring_vjp_cpu!
  // --------------------------------------------------------------------------------------------
  for (std::size_t k = 0; k < n_occ; ++k) {
    const auto& j_list = (*st.two_hop_neighbors)[k];
    const std::size_t nj = j_list.size();
    if (nj == 0) continue;
    std::vector<std::size_t> j_slot(n_occ, kInvalidPair);
    for (std::size_t s = 0; s < nj; ++s) j_slot[j_list[s]] = s;

    // Rebuild w1_ex_j[s], w2_j[s] for this k (compact O(nj * vv)).
    std::vector<std::vector<double>> w1_ex_j(nj, std::vector<double>(vv, 0.0));
    std::vector<std::vector<double>> w2_j(nj, std::vector<double>(vv, 0.0));
    std::vector<std::vector<double>> bar_w1_ex_j(nj, std::vector<double>(vv, 0.0));
    std::vector<std::vector<double>> bar_w2_j(nj, std::vector<double>(vv, 0.0));
    std::vector<double> k_kl(vv, 0.0);
    for (std::size_t l = 0; l < n_occ; ++l) {
      bool any_jl = false;
      for (std::size_t j : (*st.cc_neighbors)[l]) {
        if (j_slot[j] != kInvalidPair) {
          any_jl = true;
          break;
        }
      }
      if (!any_jl) continue;
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, naux, b_ov_by_occ[l].data(), b_ov_by_occ[k].data(),
                       k_kl.data(), 1.0, 0.0, plan);
      for (std::size_t j : (*st.cc_neighbors)[l]) {
        const std::size_t s = j_slot[j];
        if (s == kInvalidPair) continue;
        const std::size_t qid = (*st.cc_pair_lookup)[j * n_occ + l];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t rl = sq.r_pno;
        if (rl == 0 || pair_cc_weight(sq) <= 0.0) continue;
        std::vector<double> kq(n_vir * rl, 0.0), sq_tc;
        build_coupled_t2(sq, sq_tc);
        tensor::cpu_gemm('N', 'N', n_vir, rl, n_vir, k_kl.data(), sq.q_pno.data(), kq.data(), 1.0,
                         0.0, plan);
        const char tr_w1 = (j <= l) ? 'T' : 'N';
        const char tr_w2 = (j <= l) ? 'N' : 'T';
        std::vector<double> e1(n_vir * rl, 0.0), e2(n_vir * rl, 0.0);
        tensor::cpu_gemm('N', tr_w1, n_vir, rl, rl, kq.data(), sq_tc.data(), e1.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', tr_w2, n_vir, rl, rl, kq.data(), sq_tc.data(), e2.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, rl, e1.data(), sq.q_pno.data(), w1_ex_j[s].data(),
                         -0.5, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, rl, e2.data(), sq.q_pno.data(), w2_j[s].data(),
                         -0.5, 1.0, plan);
      }
    }

    std::vector<double> m_kj(naux, 0.0), g_bc(vv, 0.0), m_ov(ov, 0.0);
    for (std::size_t s = 0; s < nj; ++s) {
      const std::size_t j = j_list[s];
      for (std::size_t p = 0; p < naux; ++p) m_kj[p] = c.bt_oo[p * oo + k * n_occ + j];
      tensor::cpu_gemv('T', naux, vv, b_vv.data(), m_kj.data(), g_bc.data(), 1.0, 0.0, plan);
      if (c.t1_nonzero) {
        tensor::cpu_gemv('T', naux, ov, b_ov.data(), m_kj.data(), m_ov.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, t1.data(), m_ov.data(), g_bc.data(), -1.0,
                         1.0, plan);
      }
      for (std::size_t cc = 0; cc < n_vir; ++cc) {
        for (std::size_t b = 0; b < n_vir; ++b) w2_j[s][cc * n_vir + b] += g_bc[b * n_vir + cc];
      }

      // Reverse ring1/ring2 via compiler-generated run_sparse_cc_pair_exchange_ring_vjp_cpu!
      for (std::size_t i : (*st.cc_neighbors)[j]) {
        const std::size_t pid_ik = (*st.cc_pair_lookup)[i * n_occ + k];
        const std::size_t pid_ij = (*st.cc_pair_lookup)[i * n_occ + j];
        if (pid_ik == kInvalidPair || pid_ij == kInvalidPair) continue;
        const auto& sp_ij = pairs[pid_ij];
        const auto& sp_ik = pairs[pid_ik];
        const std::size_t r_ij = sp_ij.r_pno, r_ik = sp_ik.r_pno;
        if (r_ij == 0 || r_ik == 0 || pair_cc_weight(sp_ik) <= 0.0) continue;

        std::vector<double> tmp_vr(n_vir * r_ij, 0.0), w1_p(r_ik * r_ij, 0.0),
            w2_p(r_ik * r_ij, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, r_ij, n_vir, w1_ex_j[s].data(), sp_ij.q_pno.data(),
                         tmp_vr.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', r_ik, r_ij, n_vir, sp_ik.q_pno.data(), tmp_vr.data(),
                         w1_p.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, r_ij, n_vir, w2_j[s].data(), sp_ij.q_pno.data(),
                         tmp_vr.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', r_ik, r_ij, n_vir, sp_ik.q_pno.data(), tmp_vr.data(),
                         w2_p.data(), 1.0, 0.0, plan);

        const auto s_ij_ik = compute_pno_overlap(pid_ij, pid_ik);
        std::vector<double> tc_ik, t_ik(r_ik * r_ik, 0.0);
        build_coupled_t2(sp_ik, tc_ik);
        for (std::size_t a = 0; a < r_ik; ++a) {
          for (std::size_t cc = 0; cc < r_ik; ++cc) {
            t_ik[a * r_ik + cc] = (i <= k) ? tc_ik[a * r_ik + cc] : tc_ik[cc * r_ik + a];
          }
        }
        const auto& bh_ij = (i <= j) ? bar_h_ij[pid_ij] : bar_h_ji[pid_ij];
        const auto& bh_ji = (j <= i) ? bar_h_ij[pid_ij] : bar_h_ji[pid_ij];

        const std::size_t req_exv =
            sparse_aot::sparse_cc_pair_exchange_ring_vjp_arena_elements(1, 1, r_ij, r_ik);
        ensure_arena(aot_arena, req_exv);
        const auto exv = sparse_aot::run_sparse_cc_pair_exchange_ring_vjp_cpu(
            1, 1, r_ij, r_ik,
            sparse_aot::sparse_cc_pair_exchange_ring_vjp_Inputs{.bar_h_ij = bh_ij.data(),
                                                                .bar_h_ji = bh_ji.data(),
                                                                .s_pq = s_ij_ik.data(),
                                                                .t_q = t_ik.data(),
                                                                .w1_qp = w1_p.data(),
                                                                .w2_qp = w2_p.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        flops_acc +=
            sparse_aot::sparse_cc_pair_exchange_ring_vjp_contraction_work(1, 1, r_ij, r_ik);

        accum_bar_s_pq(pid_ij, pid_ik, exv.bar_s_pq);
        accum_bar_tc(pid_ik, exv.bar_t_q, /*transposed=*/(i > k));

        // Pull back w1_p = Q_ik^T W1 Q_ij and w2_p = Q_ik^T W2 Q_ij.
        auto pull_w_proj = [&](const std::vector<double>& w_mat, const double* bar_wp,
                               std::vector<double>& bar_w_mat) {
          std::vector<double> qb(n_vir * r_ij, 0.0);
          tensor::cpu_gemm('N', 'N', n_vir, r_ij, r_ik, sp_ik.q_pno.data(), bar_wp, qb.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, r_ij, qb.data(), sp_ij.q_pno.data(),
                           bar_w_mat.data(), 1.0, 1.0, plan);
          if (need_integral_vjp) {
            std::vector<double> wq(n_vir * r_ij, 0.0), wtq(n_vir * r_ik, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, r_ij, n_vir, w_mat.data(), sp_ij.q_pno.data(),
                             wq.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, r_ik, r_ij, wq.data(), bar_wp,
                             pno_adj_out->bar_q_pno[pid_ik].data(), 1.0, 1.0, plan);
            tensor::cpu_gemm('T', 'N', n_vir, r_ik, n_vir, w_mat.data(), sp_ik.q_pno.data(),
                             wtq.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, r_ij, r_ik, wtq.data(), bar_wp,
                             pno_adj_out->bar_q_pno[pid_ij].data(), 1.0, 1.0, plan);
          }
        };
        pull_w_proj(w1_ex_j[s], exv.bar_w1_qp, bar_w1_ex_j[s]);
        pull_w_proj(w2_j[s], exv.bar_w2_qp, bar_w2_j[s]);
      }

      // Reverse bare g_vvoo into bar_bt_oo, bar_t1, bar_b_vv, bar_b_ov.
      std::vector<double> bar_g_bc(vv, 0.0);
      for (std::size_t cc = 0; cc < n_vir; ++cc) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          bar_g_bc[b * n_vir + cc] = bar_w2_j[s][cc * n_vir + b];
        }
      }
      std::vector<double> bar_m_kj(naux, 0.0);
      tensor::cpu_gemv('N', naux, vv, b_vv.data(), bar_g_bc.data(), bar_m_kj.data(), 1.0, 0.0,
                       plan);
      if (need_integral_vjp) {
        for (std::size_t p = 0; p < naux; ++p) {
          const double mp = m_kj[p];
          double* dst = cot_out->bar_b_vv.data() + p * vv;
          for (std::size_t u = 0; u < vv; ++u) dst[u] += mp * bar_g_bc[u];
        }
      }
      if (c.t1_nonzero) {
        // g_bc -= t1^T * m_ov -> bar_t1 -= m_ov * bar_g_bc^T, bar_m_ov = -t1 * bar_g_bc.
        tensor::cpu_gemm('N', 'T', n_occ, n_vir, n_vir, m_ov.data(), bar_g_bc.data(),
                         bar_t1_out.data(), -1.0, 1.0, plan);
        std::vector<double> bar_m_ov(ov, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_vir, t1.data(), bar_g_bc.data(), bar_m_ov.data(),
                         -1.0, 0.0, plan);
        tensor::cpu_gemv('N', naux, ov, b_ov.data(), bar_m_ov.data(), bar_m_kj.data(), 1.0, 1.0,
                         plan);
        if (need_integral_vjp) {
          for (std::size_t p = 0; p < naux; ++p) {
            const double mp = m_kj[p];
            double* dst = cot_out->bar_b_ov.data() + p * ov;
            for (std::size_t u = 0; u < ov; ++u) dst[u] += mp * bar_m_ov[u];
          }
        }
      }
      for (std::size_t p = 0; p < naux; ++p) bar_bt_oo[p * oo + k * n_occ + j] += bar_m_kj[p];
    }

    // Reverse w1_ex_j / w2_j assembly over l -> bar_tc, bar_q_pno, bar_b_ov.
    for (std::size_t l = 0; l < n_occ; ++l) {
      bool any_jl = false;
      for (std::size_t j : (*st.cc_neighbors)[l]) {
        if (j_slot[j] != kInvalidPair) {
          any_jl = true;
          break;
        }
      }
      if (!any_jl) continue;
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, naux, b_ov_by_occ[l].data(), b_ov_by_occ[k].data(),
                       k_kl.data(), 1.0, 0.0, plan);
      std::vector<double> bar_k_kl(vv, 0.0);
      for (std::size_t j : (*st.cc_neighbors)[l]) {
        const std::size_t s = j_slot[j];
        if (s == kInvalidPair) continue;
        const std::size_t qid = (*st.cc_pair_lookup)[j * n_occ + l];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t rl = sq.r_pno;
        if (rl == 0 || pair_cc_weight(sq) <= 0.0) continue;
        std::vector<double> kq(n_vir * rl, 0.0), sq_tc;
        build_coupled_t2(sq, sq_tc);
        tensor::cpu_gemm('N', 'N', n_vir, rl, n_vir, k_kl.data(), sq.q_pno.data(), kq.data(), 1.0,
                         0.0, plan);
        const char tr_w1 = (j <= l) ? 'T' : 'N';
        const char tr_w2 = (j <= l) ? 'N' : 'T';
        std::vector<double> e1(n_vir * rl, 0.0), e2(n_vir * rl, 0.0);
        tensor::cpu_gemm('N', tr_w1, n_vir, rl, rl, kq.data(), sq_tc.data(), e1.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', tr_w2, n_vir, rl, rl, kq.data(), sq_tc.data(), e2.data(), 1.0, 0.0,
                         plan);

        // w1_ex -= 0.5 * e1 * Q^T; w2 -= 0.5 * e2 * Q^T.
        std::vector<double> bar_e1(n_vir * rl, 0.0), bar_e2(n_vir * rl, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, rl, n_vir, bar_w1_ex_j[s].data(), sq.q_pno.data(),
                         bar_e1.data(), -0.5, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, rl, n_vir, bar_w2_j[s].data(), sq.q_pno.data(),
                         bar_e2.data(), -0.5, 0.0, plan);
        if (need_integral_vjp) {
          tensor::cpu_gemm('T', 'N', n_vir, rl, n_vir, bar_w1_ex_j[s].data(), e1.data(),
                           pno_adj_out->bar_q_pno[qid].data(), -0.5, 1.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, rl, n_vir, bar_w2_j[s].data(), e2.data(),
                           pno_adj_out->bar_q_pno[qid].data(), -0.5, 1.0, plan);
        }
        // e1 = kq * op1(sq_tc), e2 = kq * op2(sq_tc)
        std::vector<double> bar_tc(rl * rl, 0.0), bar_kq(n_vir * rl, 0.0);
        if (j <= l) {
          // e1 = kq * tc^T -> bar_tc += bar_e1^T * kq; bar_kq += bar_e1 * tc
          tensor::cpu_gemm('T', 'N', rl, rl, n_vir, bar_e1.data(), kq.data(), bar_tc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, rl, rl, bar_e1.data(), sq_tc.data(), bar_kq.data(), 1.0,
                           1.0, plan);
          // e2 = kq * tc -> bar_tc += kq^T * bar_e2; bar_kq += bar_e2 * tc^T
          tensor::cpu_gemm('T', 'N', rl, rl, n_vir, kq.data(), bar_e2.data(), bar_tc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'T', n_vir, rl, rl, bar_e2.data(), sq_tc.data(), bar_kq.data(), 1.0,
                           1.0, plan);
        } else {
          // e1 = kq * tc -> bar_tc += kq^T * bar_e1; bar_kq += bar_e1 * tc^T
          tensor::cpu_gemm('T', 'N', rl, rl, n_vir, kq.data(), bar_e1.data(), bar_tc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'T', n_vir, rl, rl, bar_e1.data(), sq_tc.data(), bar_kq.data(), 1.0,
                           1.0, plan);
          // e2 = kq * tc^T -> bar_tc += bar_e2^T * kq; bar_kq += bar_e2 * tc
          tensor::cpu_gemm('T', 'N', rl, rl, n_vir, bar_e2.data(), kq.data(), bar_tc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, rl, rl, bar_e2.data(), sq_tc.data(), bar_kq.data(), 1.0,
                           1.0, plan);
        }
        accum_bar_tc(qid, bar_tc.data(), false);
        if (need_integral_vjp) {
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, rl, bar_kq.data(), sq.q_pno.data(),
                           bar_k_kl.data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, rl, n_vir, k_kl.data(), bar_kq.data(),
                           pno_adj_out->bar_q_pno[qid].data(), 1.0, 1.0, plan);
        }
      }
      if (need_integral_vjp) {
        // k_kl = b_ov[l]^T * b_ov[k] -> bar_b_ov[l] += b_ov[k] * bar_k_kl^T,
        //                               bar_b_ov[k] += b_ov[l] * bar_k_kl.
        std::vector<double> bar_bl(naux * n_vir, 0.0), bar_bk(naux * n_vir, 0.0);
        tensor::cpu_gemm('N', 'T', naux, n_vir, n_vir, b_ov_by_occ[k].data(), bar_k_kl.data(),
                         bar_bl.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', naux, n_vir, n_vir, b_ov_by_occ[l].data(), bar_k_kl.data(),
                         bar_bk.data(), 1.0, 0.0, plan);
        for (std::size_t p = 0; p < naux; ++p) {
          double* dl = cot_out->bar_b_ov.data() + (p * n_occ + l) * n_vir;
          double* dk = cot_out->bar_b_ov.data() + (p * n_occ + k) * n_vir;
          for (std::size_t a = 0; a < n_vir; ++a) {
            dl[a] += bar_bl[p * n_vir + a];
            dk[a] += bar_bk[p * n_vir + a];
          }
        }
      }
    }
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.4d: Coulomb ring, F_oo transfer, F_vv * T2_self!
  // --------------------------------------------------------------------------------------------
#if GENERATIVEQC_HAS_CUDA
  if (options.use_cuda) {
    std::vector<SparseCudaCoulombRingVjpItem> crv_items;
    crv_items.reserve(2 * n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      auto& bar_bvo_j_dst = (sp.i == sp.j) ? bar_bvo_q_i[pid] : bar_bvo_q_j[pid];
      crv_items.push_back(SparseCudaCoulombRingVjpItem{
          .n_aux = naux,
          .r = r,
          .bar_h_coul = bar_h_ij[pid].data(),
          .bvo_q = c.bvo_q_j[pid].data(),
          .xa_q = c.xa_q[pid].data(),
          .xb_q = c.xb_q[pid].data(),
          .bar_bvo_q_out = bar_bvo_j_dst.data(),
          .bar_xa_q_out = bar_xa_q[pid].data(),
          .bar_xb_q_out = bar_xb_q[pid].data(),
      });
      if (sp.i != sp.j) {
        crv_items.push_back(SparseCudaCoulombRingVjpItem{
            .n_aux = naux,
            .r = r,
            .bar_h_coul = bar_h_ji[pid].data(),
            .bvo_q = c.bvo_q_i[pid].data(),
            .xa_q = c.xb_q[pid].data(),
            .xb_q = c.xa_q[pid].data(),
            .bar_bvo_q_out = bar_bvo_q_i[pid].data(),
            .bar_xa_q_out = bar_xb_q[pid].data(),
            .bar_xb_q_out = bar_xa_q[pid].data(),
        });
      }
    }
    flops_acc += run_sparse_dlpno_coulomb_ring_vjp_batch_cuda(
        crv_items, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
  }
#endif
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;

#if GENERATIVEQC_HAS_CUDA
    if (!options.use_cuda)
#endif
    {
      // Reverse Coulomb ring via compiler-generated run_sparse_cc_pair_coulomb_ring_vjp_cpu!
      const std::size_t req_crv =
          sparse_aot::sparse_cc_pair_coulomb_ring_vjp_arena_elements(naux, 1, r, 1);
      ensure_arena(aot_arena, req_crv);
      const auto crv_ij = sparse_aot::run_sparse_cc_pair_coulomb_ring_vjp_cpu(
          naux, 1, r, 1,
          sparse_aot::sparse_cc_pair_coulomb_ring_vjp_Inputs{.bar_h_coul = bar_h_ij[pid].data(),
                                                             .bvo_q = c.bvo_q_j[pid].data(),
                                                             .xa_q = c.xa_q[pid].data(),
                                                             .xb_q = c.xb_q[pid].data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      auto& bar_bvo_j_dst = (sp.i == sp.j) ? bar_bvo_q_i[pid] : bar_bvo_q_j[pid];
      for (std::size_t u = 0; u < naux * r; ++u) {
        bar_bvo_j_dst[u] += crv_ij.bar_bvo_q[u];
        bar_xa_q[pid][u] += crv_ij.bar_xa_q[u];
        bar_xb_q[pid][u] += crv_ij.bar_xb_q[u];
      }
      flops_acc += sparse_aot::sparse_cc_pair_coulomb_ring_vjp_contraction_work(naux, 1, r, 1);
      if (sp.i != sp.j) {
        const auto crv_ji = sparse_aot::run_sparse_cc_pair_coulomb_ring_vjp_cpu(
            naux, 1, r, 1,
            sparse_aot::sparse_cc_pair_coulomb_ring_vjp_Inputs{.bar_h_coul = bar_h_ji[pid].data(),
                                                               .bvo_q = c.bvo_q_i[pid].data(),
                                                               .xa_q = c.xb_q[pid].data(),
                                                               .xb_q = c.xa_q[pid].data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        for (std::size_t u = 0; u < naux * r; ++u) {
          bar_bvo_q_i[pid][u] += crv_ji.bar_bvo_q[u];
          bar_xb_q[pid][u] += crv_ji.bar_xa_q[u];
          bar_xa_q[pid][u] += crv_ji.bar_xb_q[u];
        }
        flops_acc += sparse_aot::sparse_cc_pair_coulomb_ring_vjp_contraction_work(naux, 1, r, 1);
      }
    }

    // Reverse -sum_k F_oo[k, occ_a] * (S_pq * T_dir * S_pq^T) via transfer_contract_vjp!
    auto rev_foo = [&](std::size_t occ_a, std::size_t occ_b, const std::vector<double>& bh) {
      for (std::size_t k : (*st.cc_neighbors)[occ_b]) {
        const double fki = c.f_oo[k * n_occ + occ_a];
        const std::size_t qid = (*st.cc_pair_lookup)[k * n_occ + occ_b];
        if (qid == kInvalidPair) continue;
        const auto& sq = pairs[qid];
        const std::size_t rq = sq.r_pno;
        if (rq == 0 || pair_cc_weight(sq) <= 0.0) continue;
        const auto s_pq = compute_pno_overlap(pid, qid);
        std::vector<double> sq_tc;
        build_coupled_t2(sq, sq_tc);
        std::vector<double> sq_dir(rq * rq, 0.0);
        if (k <= occ_b) {
          sq_dir = std::move(sq_tc);
        } else {
          for (std::size_t a = 0; a < rq; ++a) {
            for (std::size_t b = 0; b < rq; ++b) sq_dir[a * rq + b] = sq_tc[b * rq + a];
          }
        }
        // Primal y_p for bar_f_oo[k, occ_a]:
        const std::size_t req_tr =
            sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_tr);
        const auto tr = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = sq_dir.data(),
                                                                .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        double dot_fy = 0.0;
        for (std::size_t idx = 0; idx < r * r; ++idx) dot_fy += bh[idx] * tr.y_p[idx];
        bar_f_oo[k * n_occ + occ_a] -= dot_fy;

        if (std::abs(fki) <= 1.0e-16) continue;
        std::vector<double> bar_y(r * r, 0.0);
        for (std::size_t idx = 0; idx < r * r; ++idx) bar_y[idx] = -fki * bh[idx];
        const std::size_t req_trv =
            sparse_aot::sparse_cc_pair_transfer_contract_vjp_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_trv);
        const auto trv = sparse_aot::run_sparse_cc_pair_transfer_contract_vjp_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_vjp_Inputs{
                .bar_y_p = bar_y.data(), .m_q = sq_dir.data(), .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        flops_acc += sparse_aot::sparse_cc_pair_transfer_contract_vjp_contraction_work(1, 1, r, rq);
        accum_bar_s_pq(pid, qid, trv.bar_s_pq);
        accum_bar_tc(qid, trv.bar_m_q, /*transposed=*/(k > occ_b));
      }
    };
    rev_foo(sp.i, sp.j, bar_h_ij[pid]);
    if (sp.i != sp.j) rev_foo(sp.j, sp.i, bar_h_ji[pid]);

    // Reverse h_ij += f_vv_pairs[pid] * t2_self, h_ji += f_vv_pairs[pid] * t2_self^T.
    std::vector<double> t2_self;
    build_self_weighted_t2(sp, t2_self);
    std::vector<double> bar_ts(r * r, 0.0);
    tensor::cpu_gemm('N', 'T', r, r, r, bar_h_ij[pid].data(), t2_self.data(),
                     bar_f_vv_pairs[pid].data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('T', 'N', r, r, r, c.f_vv_pairs[pid].data(), bar_h_ij[pid].data(),
                     bar_ts.data(), 1.0, 1.0, plan);
    if (sp.i != sp.j) {
      tensor::cpu_gemm('N', 'N', r, r, r, bar_h_ji[pid].data(), t2_self.data(),
                       bar_f_vv_pairs[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', r, r, r, bar_h_ji[pid].data(), c.f_vv_pairs[pid].data(),
                       bar_ts.data(), 1.0, 1.0, plan);
    }
    accum_bar_t2_self(pid, bar_ts.data());
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.4c: W_oooo transfers via transfer_contract_vjp!
  // --------------------------------------------------------------------------------------------
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || (*st.overlapping_pairs)[pid].empty()) continue;
    std::vector<std::size_t> occ_pos(n_occ, kInvalidPair);
    std::vector<std::size_t> occ_list;
    for (std::size_t qid : (*st.overlapping_pairs)[pid]) {
      const auto& sq = pairs[qid];
      if (sq.r_pno == 0 || pair_cc_weight(sq) <= 0.0) continue;
      if (occ_pos[sq.i] == kInvalidPair) {
        occ_pos[sq.i] = occ_list.size();
        occ_list.push_back(sq.i);
      }
      if (occ_pos[sq.j] == kInvalidPair) {
        occ_pos[sq.j] = occ_list.size();
        occ_list.push_back(sq.j);
      }
    }
    const std::size_t n_loc_occ = occ_list.size();
    if (n_loc_occ == 0) continue;
    std::vector<double> b_in(n_loc_occ * naux * n_vir, 0.0);
    for (std::size_t idx = 0; idx < n_loc_occ; ++idx) {
      const std::size_t k = occ_list[idx];
      for (std::size_t p = 0; p < naux; ++p) {
        std::copy_n(b_ov.data() + (p * n_occ + k) * n_vir, n_vir,
                    b_in.data() + (idx * naux + p) * n_vir);
      }
    }
    std::vector<double> b_kq(n_loc_occ * naux * r, 0.0), b_kqt(n_loc_occ * naux * r, 0.0);
    tensor::cpu_gemm('N', 'N', n_loc_occ * naux, r, n_vir, b_in.data(), sp.q_pno.data(),
                     b_kq.data(), 1.0, 0.0, plan);
    std::vector<double> t2_self;
    build_self_weighted_t2(sp, t2_self);
    tensor::cpu_gemm('N', 'N', n_loc_occ * naux, r, r, b_kq.data(), t2_self.data(), b_kqt.data(),
                     1.0, 0.0, plan);
    std::vector<double> bar_b_kq(n_loc_occ * naux * r, 0.0), bar_b_kqt(n_loc_occ * naux * r, 0.0);

    auto eval_w = [&](std::size_t k, std::size_t l) {
      double w = 0.0;
      for (std::size_t p = 0; p < naux; ++p) {
        const double* boo = c.bt_oo.data() + p * oo;
        w += boo[k * n_occ + sp.i] * boo[l * n_occ + sp.j];
      }
      const double* lhs = b_kqt.data() + occ_pos[k] * naux * r;
      const double* rhs = b_kq.data() + occ_pos[l] * naux * r;
      for (std::size_t u = 0; u < naux * r; ++u) w += lhs[u] * rhs[u];
      return w;
    };
    auto accum_bar_w = [&](std::size_t k, std::size_t l, double bw) {
      if (bw == 0.0) return;
      for (std::size_t p = 0; p < naux; ++p) {
        const double* boo = c.bt_oo.data() + p * oo;
        double* bboo = bar_bt_oo.data() + p * oo;
        bboo[k * n_occ + sp.i] += bw * boo[l * n_occ + sp.j];
        bboo[l * n_occ + sp.j] += bw * boo[k * n_occ + sp.i];
      }
      const double* lhs = b_kqt.data() + occ_pos[k] * naux * r;
      const double* rhs = b_kq.data() + occ_pos[l] * naux * r;
      double* blhs = bar_b_kqt.data() + occ_pos[k] * naux * r;
      double* brhs = bar_b_kq.data() + occ_pos[l] * naux * r;
      for (std::size_t u = 0; u < naux * r; ++u) {
        blhs[u] += bw * rhs[u];
        brhs[u] += bw * lhs[u];
      }
    };

    for (std::size_t qid : (*st.overlapping_pairs)[pid]) {
      const auto& sq = pairs[qid];
      const std::size_t rq = sq.r_pno;
      if (rq == 0 || pair_cc_weight(sq) <= 0.0) continue;
      const auto s_pq = compute_pno_overlap(pid, qid);
      std::vector<double> sq_tc;
      build_coupled_t2(sq, sq_tc);

      auto rev_one_w = [&](std::size_t k, std::size_t l, const std::vector<double>& m_q,
                           bool trans_q) {
        const double w_val = eval_w(k, l);
        const std::size_t req_tr =
            sparse_aot::sparse_cc_pair_transfer_contract_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_tr);
        const auto tr = sparse_aot::run_sparse_cc_pair_transfer_contract_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_Inputs{.m_q = m_q.data(),
                                                                .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        double bw = 0.0;
        for (std::size_t idx = 0; idx < r * r; ++idx) bw += bar_r2_in[pid][idx] * tr.y_p[idx];
        accum_bar_w(k, l, bw);
        if (std::abs(w_val) <= 1.0e-16) return;
        std::vector<double> bar_y(r * r, 0.0);
        for (std::size_t idx = 0; idx < r * r; ++idx) bar_y[idx] = w_val * bar_r2_in[pid][idx];
        const std::size_t req_trv =
            sparse_aot::sparse_cc_pair_transfer_contract_vjp_arena_elements(1, 1, r, rq);
        ensure_arena(aot_arena, req_trv);
        const auto trv = sparse_aot::run_sparse_cc_pair_transfer_contract_vjp_cpu(
            1, 1, r, rq,
            sparse_aot::sparse_cc_pair_transfer_contract_vjp_Inputs{
                .bar_y_p = bar_y.data(), .m_q = m_q.data(), .s_pq = s_pq.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        flops_acc += sparse_aot::sparse_cc_pair_transfer_contract_vjp_contraction_work(1, 1, r, rq);
        accum_bar_s_pq(pid, qid, trv.bar_s_pq);
        accum_bar_tc(qid, trv.bar_m_q, trans_q);
      };
      rev_one_w(sq.i, sq.j, sq_tc, false);
      if (sq.i != sq.j) {
        std::vector<double> sq_tc_t(rq * rq, 0.0);
        for (std::size_t a = 0; a < rq; ++a) {
          for (std::size_t b = 0; b < rq; ++b) sq_tc_t[a * rq + b] = sq_tc[b * rq + a];
        }
        rev_one_w(sq.j, sq.i, sq_tc_t, true);
      }
    }

    // Reverse b_kqt = b_kq * t2_self -> bar_t2_self, bar_b_kq.
    std::vector<double> bar_ts(r * r, 0.0);
    tensor::cpu_gemm('T', 'N', r, r, n_loc_occ * naux, b_kq.data(), bar_b_kqt.data(), bar_ts.data(),
                     1.0, 0.0, plan);
    accum_bar_t2_self(pid, bar_ts.data());
    if (need_integral_vjp) {
      tensor::cpu_gemm('N', 'T', n_loc_occ * naux, r, r, bar_b_kqt.data(), t2_self.data(),
                       bar_b_kq.data(), 1.0, 1.0, plan);
      // Reverse b_kq = b_in * Q_p -> bar_q_pno, bar_b_ov.
      tensor::cpu_gemm('T', 'N', n_vir, r, n_loc_occ * naux, b_in.data(), bar_b_kq.data(),
                       pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
      std::vector<double> bar_b_in(n_loc_occ * naux * n_vir, 0.0);
      tensor::cpu_gemm('N', 'T', n_loc_occ * naux, n_vir, r, bar_b_kq.data(), sp.q_pno.data(),
                       bar_b_in.data(), 1.0, 0.0, plan);
      for (std::size_t idx = 0; idx < n_loc_occ; ++idx) {
        const std::size_t k = occ_list[idx];
        for (std::size_t p = 0; p < naux; ++p) {
          double* dst = cot_out->bar_b_ov.data() + (p * n_occ + k) * n_vir;
          const double* src = bar_b_in.data() + (idx * naux + p) * n_vir;
          for (std::size_t a = 0; a < n_vir; ++a) dst[a] += src[a];
        }
      }
    }
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.4b (bt_vo^T bt_vo) & Step 4.4a (PP ladder + dress_bvv via compiler VJPs)!
  // --------------------------------------------------------------------------------------------
#if GENERATIVEQC_HAS_CUDA
  std::vector<std::vector<double>> cuda_bar_bt_vv(options.use_cuda ? n_pairs : 0);
  std::vector<std::vector<double>> cuda_bar_t2_pp(options.use_cuda ? n_pairs : 0);
  if (options.use_cuda) {
    const std::size_t align = std::max<std::size_t>(1, options.gpu_bucket_alignment);
    const std::uint64_t btvv_gen = c.cuda_btvv_generation;
    bool any_need_b_vjp = need_integral_vjp || !c.t1_nonzero;
    if (!any_need_b_vjp) {
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        if (pairs[pid].r_pno > 0 && !pairs[pid].fit.active_aux.empty() &&
            !c.dress_act_k[pid].empty()) {
          any_need_b_vjp = true;
          break;
        }
      }
    }
    const bool resident_hit = has_resident_ladder_vjp_cuda(st.cuda_ctx, btvv_gen, any_need_b_vjp,
                                                           options.device_memory_budget_bytes);
    auto checked_mul_fv = [](std::size_t a, std::size_t b, const char* what) -> std::size_t {
      if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("SparseDlpno CUDA VJP overflow in ") + what);
      }
      return a * b;
    };
    auto checked_ceil_fv = [&](std::size_t x, std::size_t a) -> std::size_t {
      if (x == 0) return 0;
      if (a - 1 > std::numeric_limits<std::size_t>::max() - x) {
        throw std::overflow_error("SparseDlpno CUDA VJP bucket alignment overflow");
      }
      return checked_mul_fv((x + a - 1) / a, a, "vjp bucket align");
    };
    std::map<std::pair<std::size_t, std::size_t>, std::vector<std::size_t>> bucket_pids;
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      const std::size_t m = sp.fit.active_aux.size();
      if (r == 0 || m == 0) continue;
      const std::size_t r_pad = checked_ceil_fv(r, align);
      const std::size_t m_pad = checked_ceil_fv(m, align);
      const std::size_t rr_chk = checked_mul_fv(r_pad, r_pad, "vjp r_pad^2");
      (void)checked_mul_fv(m_pad, rr_chk, "vjp m_pad*r_pad^2");
      bucket_pids[{r_pad, m_pad}].push_back(pid);
    }
    std::vector<SparseCudaLadderVjpBucket> vjp_buckets;
    std::vector<std::vector<std::size_t>> bucket_pid_lists;
    vjp_buckets.reserve(bucket_pids.size());
    bucket_pid_lists.reserve(bucket_pids.size());
    for (auto& [dims, pids] : bucket_pids) {
      const std::size_t r_pad = dims.first;
      const std::size_t m_pad = dims.second;
      const std::size_t rr = r_pad * r_pad;
      const std::size_t mrr = m_pad * rr;
      // Also request bar_bt_vv when !c.t1_nonzero because the zero-T1 dressing VJP still
      // differentiates bt_vv w.r.t. T1 at T1=0 (#3621 §5).
      bool bucket_need_b_vjp = need_integral_vjp || !c.t1_nonzero;
      if (!bucket_need_b_vjp) {
        for (std::size_t pid : pids) {
          if (!c.dress_act_k[pid].empty()) {
            bucket_need_b_vjp = true;
            break;
          }
        }
      }
      SparseCudaLadderVjpBucket b{};
      b.n_pairs = pids.size();
      b.r_pad = r_pad;
      b.m_pad = m_pad;
      b.b_vv_generation = btvv_gen;
      b.need_bar_bt_vv = bucket_need_b_vjp;
      b.bar_r_pp.assign(b.n_pairs * rr, 0.0);
      if (bucket_need_b_vjp) b.t2.assign(b.n_pairs * rr, 0.0);
      if (!resident_hit) b.b_vv.assign(b.n_pairs * mrr, 0.0);
      for (std::size_t idx = 0; idx < b.n_pairs; ++idx) {
        const std::size_t pid = pids[idx];
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        const std::size_t m = sp.fit.active_aux.size();
        double* dst_br = b.bar_r_pp.data() + idx * rr;
        for (std::size_t a = 0; a < r; ++a) {
          std::copy_n(bar_r2_in[pid].data() + a * r, r, dst_br + a * r_pad);
        }
        if (bucket_need_b_vjp) {
          std::vector<double> t2_self;
          build_self_weighted_t2(sp, t2_self);
          double* dst_t2 = b.t2.data() + idx * rr;
          for (std::size_t a = 0; a < r; ++a) {
            std::copy_n(t2_self.data() + a * r, r, dst_t2 + a * r_pad);
          }
        }
        if (!resident_hit) {
          double* dst_b = b.b_vv.data() + idx * mrr;
          for (std::size_t q = 0; q < m; ++q) {
            for (std::size_t a = 0; a < r; ++a) {
              std::copy_n(c.bt_vv_p[pid].data() + (q * r + a) * r, r,
                          dst_b + (q * r_pad + a) * r_pad);
            }
          }
        }
      }
      vjp_buckets.push_back(std::move(b));
      bucket_pid_lists.push_back(std::move(pids));
    }
    flops_acc += run_sparse_dlpno_ladder_vjp_buckets_cuda(
        vjp_buckets, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
    for (std::size_t bi = 0; bi < vjp_buckets.size(); ++bi) {
      const auto& b = vjp_buckets[bi];
      const auto& pids = bucket_pid_lists[bi];
      const std::size_t r_pad = b.r_pad;
      const std::size_t rr = r_pad * r_pad;
      const std::size_t mrr = b.m_pad * rr;
      for (std::size_t idx = 0; idx < b.n_pairs; ++idx) {
        const std::size_t pid = pids[idx];
        const auto& sp = pairs[pid];
        const std::size_t r = sp.r_pno;
        const std::size_t m = sp.fit.active_aux.size();
        cuda_bar_t2_pp[pid].assign(r * r, 0.0);
        const double* src_bt = b.bar_t2.data() + idx * rr;
        for (std::size_t a = 0; a < r; ++a) {
          std::copy_n(src_bt + a * r_pad, r, cuda_bar_t2_pp[pid].data() + a * r);
        }
        if (b.need_bar_bt_vv) {
          cuda_bar_bt_vv[pid].assign(m * r * r, 0.0);
          const double* src_bb = b.bar_bt_vv.data() + idx * mrr;
          for (std::size_t q = 0; q < m; ++q) {
            for (std::size_t a = 0; a < r; ++a) {
              std::copy_n(src_bb + (q * r_pad + a) * r_pad, r,
                          cuda_bar_bt_vv[pid].data() + (q * r + a) * r);
            }
          }
        }
      }
    }
  }
#endif
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const std::size_t m = sp.fit.active_aux.size();
    if (r == 0) continue;

    // 4.4b: r2[pid] += bvo_q_i^T * bvo_q_j
    if (sp.i == sp.j) {
      tensor::cpu_gemm('N', 'T', naux, r, r, c.bvo_q_i[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_i[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', naux, r, r, c.bvo_q_i[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_i[pid].data(), 1.0, 1.0, plan);
    } else {
      tensor::cpu_gemm('N', 'T', naux, r, r, c.bvo_q_j[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_i[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', naux, r, r, c.bvo_q_i[pid].data(), bar_r2_in[pid].data(),
                       bar_bvo_q_j[pid].data(), 1.0, 1.0, plan);
    }
    auto pull_bvo_q = [&](std::size_t occ_idx, const std::vector<double>& bar_bq) {
      std::vector<double> bar_v(naux * n_vir, 0.0);
      tensor::cpu_gemm('N', 'T', naux, n_vir, r, bar_bq.data(), sp.q_pno.data(), bar_v.data(), 1.0,
                       0.0, plan);
      for (std::size_t p = 0; p < naux; ++p) {
        double* dst = bar_bt_vo.data() + p * ov;
        for (std::size_t a = 0; a < n_vir; ++a) dst[a * n_occ + occ_idx] += bar_v[p * n_vir + a];
      }
      if (need_integral_vjp) {
        std::vector<double> v_occ(naux * n_vir, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
          const double* bvo_p = c.bt_vo.data() + p * ov;
          for (std::size_t a = 0; a < n_vir; ++a) v_occ[p * n_vir + a] = bvo_p[a * n_occ + occ_idx];
        }
        tensor::cpu_gemm('T', 'N', n_vir, r, naux, v_occ.data(), bar_bq.data(),
                         pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
      }
    };
    pull_bvo_q(sp.i, bar_bvo_q_i[pid]);
    if (sp.i != sp.j) pull_bvo_q(sp.j, bar_bvo_q_j[pid]);

    // 4.4a: PP ladder via run_sparse_cc_pair_pp_ladder_vjp_{cpu,cuda} & dress_bvv_vjp_cpu!
    if (m > 0) {
      std::vector<double> bar_bt_vv;
#if GENERATIVEQC_HAS_CUDA
      if (options.use_cuda) {
        accum_bar_t2_self(pid, cuda_bar_t2_pp[pid].data());
        bar_bt_vv = std::move(cuda_bar_bt_vv[pid]);
      } else
#endif
      {
        std::vector<double> t2_self;
        build_self_weighted_t2(sp, t2_self);
        const std::size_t req_ppv =
            sparse_aot::sparse_cc_pair_pp_ladder_vjp_arena_elements(m, 1, r, 1);
        ensure_arena(aot_arena, req_ppv);
        const auto ppv = sparse_aot::run_sparse_cc_pair_pp_ladder_vjp_cpu(
            m, 1, r, 1,
            sparse_aot::sparse_cc_pair_pp_ladder_vjp_Inputs{.bar_r_pp = bar_r2_in[pid].data(),
                                                            .bt_vv = c.bt_vv_p[pid].data(),
                                                            .t2 = t2_self.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        flops_acc += sparse_aot::sparse_cc_pair_pp_ladder_vjp_contraction_work(m, 1, r, 1);
        accum_bar_t2_self(pid, ppv.bar_t2);
        bar_bt_vv.assign(ppv.bar_bt_vv, ppv.bar_bt_vv + m * r * r);
      }
      std::vector<double> bar_b_vv0(m * r * r, 0.0);
      std::vector<double> bar_l_fit_pair(sp.fit.use_global_df ? 0 : (m * m), 0.0);

      // Reverse bt_vv_p = b_vv_pno0 - einsum("ka,pkb->pab", t1_q, b_ov_loc_kq)
      if (!c.dress_act_k[pid].empty()) {
        const auto& act_k = c.dress_act_k[pid];
        const std::size_t nk = act_k.size();
        std::vector<double> t1_q(n_occ * r, 0.0), t1_act(nk * r, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, r, n_vir, t1.data(), sp.q_pno.data(), t1_q.data(), 1.0,
                         0.0, plan);
        for (std::size_t idx = 0; idx < nk; ++idx) {
          std::copy_n(t1_q.data() + act_k[idx] * r, r, t1_act.data() + idx * r);
        }
        const std::size_t req_drv =
            sparse_aot::sparse_cc_pair_dress_bvv_vjp_arena_elements(m, nk, r, 1);
        ensure_arena(aot_arena, req_drv);
        const auto drv = sparse_aot::run_sparse_cc_pair_dress_bvv_vjp_cpu(
            m, nk, r, 1,
            sparse_aot::sparse_cc_pair_dress_bvv_vjp_Inputs{.b_ov_q = c.b_ov_loc_kq[pid].data(),
                                                            .bar_bt_vv = bar_bt_vv.data(),
                                                            .t1_q = t1_act.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        flops_acc += sparse_aot::sparse_cc_pair_dress_bvv_vjp_contraction_work(m, nk, r, 1);

        std::copy_n(drv.bar_b_vv0, m * r * r, bar_b_vv0.data());
        // Pull back bar_t1_q [nk, r] through t1_q = t1 * Q_p -> bar_t1, bar_q_pno.
        std::vector<double> bar_t1_act(drv.bar_t1_q, drv.bar_t1_q + nk * r);
        std::vector<double> bt1_v(nk * n_vir, 0.0);
        tensor::cpu_gemm('N', 'T', nk, n_vir, r, bar_t1_act.data(), sp.q_pno.data(), bt1_v.data(),
                         1.0, 0.0, plan);
        for (std::size_t idx = 0; idx < nk; ++idx) {
          const std::size_t ko = act_k[idx];
          for (std::size_t a = 0; a < n_vir; ++a)
            bar_t1_out[ko * n_vir + a] += bt1_v[idx * n_vir + a];
        }
        if (need_integral_vjp) {
          std::vector<double> t1_sub(nk * n_vir, 0.0);
          for (std::size_t idx = 0; idx < nk; ++idx) {
            std::copy_n(t1.data() + act_k[idx] * n_vir, n_vir, t1_sub.data() + idx * n_vir);
          }
          tensor::cpu_gemm('T', 'N', n_vir, r, nk, t1_sub.data(), bar_t1_act.data(),
                           pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);

          // Pull back bar_b_ov_q [m, nk, r].
          std::vector<double> bar_bov_kq(drv.bar_b_ov_q, drv.bar_b_ov_q + m * nk * r);
          if (sp.fit.use_global_df) {
            std::vector<double> bov_k(nk * n_vir, 0.0), bar_bov_k(nk * n_vir, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
              for (std::size_t idx = 0; idx < nk; ++idx) {
                std::copy_n(b_ov.data() + (p * n_occ + act_k[idx]) * n_vir, n_vir,
                            bov_k.data() + idx * n_vir);
              }
              tensor::cpu_gemm('T', 'N', n_vir, r, nk, bov_k.data(), bar_bov_kq.data() + p * nk * r,
                               pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
              tensor::cpu_gemm('N', 'T', nk, n_vir, r, bar_bov_kq.data() + p * nk * r,
                               sp.q_pno.data(), bar_bov_k.data(), 1.0, 0.0, plan);
              for (std::size_t idx = 0; idx < nk; ++idx) {
                double* dst = cot_out->bar_b_ov.data() + (p * n_occ + act_k[idx]) * n_vir;
                for (std::size_t a = 0; a < n_vir; ++a) dst[a] += bar_bov_k[idx * n_vir + a];
              }
            }
          } else {
            // Local DF: b_ov_loc_kq = L_fit * eov_raw; eov_raw from local 3c + c_pno = c_vir * Q_p.
            std::vector<double> c_pno(nbf * r, 0.0);
            tensor::cpu_gemm('N', 'N', nbf, r, n_vir, st.c_vir->data(), sp.q_pno.data(),
                             c_pno.data(), 1.0, 0.0, plan);
            std::vector<double> eov_raw(m * nk * r, 0.0);
            std::vector<double> ao_slice(nbf * nbf, 0.0), l_col(nbf, 0.0), h_mu(nbf, 0.0);
            for (std::size_t q = 0; q < m; ++q) {
              const std::size_t s = sp.fit.active_aux[q];
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                for (std::size_t nu = 0; nu < nbf; ++nu) {
                  ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
                }
              }
              for (std::size_t idx = 0; idx < nk; ++idx) {
                const std::size_t ko = act_k[idx];
                for (std::size_t nu = 0; nu < nbf; ++nu) l_col[nu] = (*st.l_occ)[nu * n_occ + ko];
                tensor::cpu_gemv('N', nbf, nbf, ao_slice.data(), l_col.data(), h_mu.data(), 1.0,
                                 0.0, plan);
                tensor::cpu_gemv('T', nbf, r, c_pno.data(), h_mu.data(),
                                 eov_raw.data() + (q * nk + idx) * r, 1.0, 0.0, plan);
              }
            }
            const double* l_ptr =
                sp.fit.use_ref_w_metric ? ref.w_metric.data() : sp.fit.l_fit.data();
            tensor::cpu_gemm('N', 'T', m, m, nk * r, bar_bov_kq.data(), eov_raw.data(),
                             bar_l_fit_pair.data(), 1.0, 1.0, plan);
            std::vector<double> bar_eov_raw(m * nk * r, 0.0);
            tensor::cpu_gemm('T', 'N', m, nk * r, m, l_ptr, bar_bov_kq.data(), bar_eov_raw.data(),
                             1.0, 0.0, plan);
            std::vector<double> bar_c_pno(nbf * r, 0.0);
            std::vector<double> bar_eov_k(m * r, 0.0);
            for (std::size_t idx = 0; idx < nk; ++idx) {
              for (std::size_t q = 0; q < m; ++q) {
                std::copy_n(bar_eov_raw.data() + (q * nk + idx) * r, r, bar_eov_k.data() + q * r);
              }
              pullback_local_3c_ov(ref, *st.l_occ, n_occ, c_pno, sp.fit.active_aux, act_k[idx], r,
                                   bar_eov_k, cot_out->bar_l_occ, bar_c_pno,
                                   cot_out->bar_3c_ao_extra, plan, flops_acc);
            }
            tensor::cpu_gemm('N', 'T', nbf, n_vir, r, bar_c_pno.data(), sp.q_pno.data(),
                             cot_out->bar_c_vir.data(), 1.0, 1.0, plan);
            tensor::cpu_gemm('T', 'N', n_vir, r, nbf, st.c_vir->data(), bar_c_pno.data(),
                             pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
          }
        }
      } else {
        bar_b_vv0 = bar_bt_vv;
        // Also when t1_nonzero was false, still check d(bt_vv)/d(t1) = -b_ov_loc_kq for Lambda!
        // Note: d(bt_vv)/d(t1) at t1==0 is -sum_k d(t1_q[k, a]) * b_ov_loc_kq[p, k, b]!
        // We MUST include this term in bar_t1_out even when t1==0 (exact Jacobian at t1==0)!
        if (!c.t1_nonzero) {
          std::vector<double> b_ov_all(m * n_occ * r, 0.0);
          if (sp.fit.use_global_df) {
            for (std::size_t p = 0; p < naux; ++p) {
              tensor::cpu_gemm('N', 'N', n_occ, r, n_vir, b_ov.data() + p * ov, sp.q_pno.data(),
                               b_ov_all.data() + p * n_occ * r, 1.0, 0.0, plan);
            }
          } else {
            std::vector<double> c_pno(nbf * r, 0.0);
            tensor::cpu_gemm('N', 'N', nbf, r, n_vir, st.c_vir->data(), sp.q_pno.data(),
                             c_pno.data(), 1.0, 0.0, plan);
            std::vector<double> eov_raw(m * n_occ * r, 0.0);
            std::vector<double> ao_slice(nbf * nbf, 0.0), l_col(nbf, 0.0), h_mu(nbf, 0.0);
            for (std::size_t q = 0; q < m; ++q) {
              const std::size_t s = sp.fit.active_aux[q];
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                for (std::size_t nu = 0; nu < nbf; ++nu) {
                  ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
                }
              }
              for (std::size_t ko = 0; ko < n_occ; ++ko) {
                for (std::size_t nu = 0; nu < nbf; ++nu) l_col[nu] = (*st.l_occ)[nu * n_occ + ko];
                tensor::cpu_gemv('N', nbf, nbf, ao_slice.data(), l_col.data(), h_mu.data(), 1.0,
                                 0.0, plan);
                tensor::cpu_gemv('T', nbf, r, c_pno.data(), h_mu.data(),
                                 eov_raw.data() + (q * n_occ + ko) * r, 1.0, 0.0, plan);
              }
            }
            const double* l_ptr =
                sp.fit.use_ref_w_metric ? ref.w_metric.data() : sp.fit.l_fit.data();
            tensor::cpu_gemm('N', 'N', m, n_occ * r, m, l_ptr, eov_raw.data(), b_ov_all.data(), 1.0,
                             0.0, plan);
          }
          std::vector<double> zero_t1(n_occ * r, 0.0);
          const std::size_t req_drv =
              sparse_aot::sparse_cc_pair_dress_bvv_vjp_arena_elements(m, n_occ, r, 1);
          ensure_arena(aot_arena, req_drv);
          const auto drv = sparse_aot::run_sparse_cc_pair_dress_bvv_vjp_cpu(
              m, n_occ, r, 1,
              sparse_aot::sparse_cc_pair_dress_bvv_vjp_Inputs{
                  .b_ov_q = b_ov_all.data(), .bar_bt_vv = bar_bt_vv.data(), .t1_q = zero_t1.data()},
              aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
          tensor::cpu_gemm('N', 'T', n_occ, n_vir, r, drv.bar_t1_q, sp.q_pno.data(),
                           bar_t1_out.data(), 1.0, 1.0, plan);
        }
      }

      // Pull back bar_b_vv0 [m, r, r] when need_integral_vjp.
      if (need_integral_vjp) {
        if (sp.fit.use_global_df) {
          std::vector<double> tmp(n_vir * r, 0.0), qb(n_vir * r, 0.0);
          for (std::size_t p = 0; p < naux; ++p) {
            const double* bvv_p = b_vv.data() + p * vv;
            const double* bar_p = bar_b_vv0.data() + p * r * r;
            // b_vv_pno0[p] = Q^T b_vv[p] Q
            tensor::cpu_gemm('N', 'N', n_vir, r, r, sp.q_pno.data(), bar_p, qb.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, r, qb.data(), sp.q_pno.data(),
                             cot_out->bar_b_vv.data() + p * vv, 1.0, 1.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, bvv_p, sp.q_pno.data(), tmp.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, r, r, tmp.data(), bar_p,
                             pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
            tensor::cpu_gemm('T', 'N', n_vir, r, n_vir, bvv_p, sp.q_pno.data(), tmp.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, r, r, tmp.data(), bar_p,
                             pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
          }
        } else {
          // Local DF b_vv_pno0 = L_fit * raw_m, raw_m = c_pno^T (..|s) c_pno.
          std::vector<double> c_pno(nbf * r, 0.0);
          tensor::cpu_gemm('N', 'N', nbf, r, n_vir, st.c_vir->data(), sp.q_pno.data(), c_pno.data(),
                           1.0, 0.0, plan);
          std::vector<double> raw_m(m * r * r, 0.0), ao_slice(nbf * nbf, 0.0), half(nbf * r, 0.0);
          for (std::size_t q = 0; q < m; ++q) {
            const std::size_t s = sp.fit.active_aux[q];
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              for (std::size_t nu = 0; nu < nbf; ++nu) {
                ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
              }
            }
            tensor::cpu_gemm('N', 'N', nbf, r, nbf, ao_slice.data(), c_pno.data(), half.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('T', 'N', r, r, nbf, c_pno.data(), half.data(),
                             raw_m.data() + q * r * r, 1.0, 0.0, plan);
          }
          const double* l_ptr = sp.fit.use_ref_w_metric ? ref.w_metric.data() : sp.fit.l_fit.data();
          tensor::cpu_gemm('N', 'T', m, m, r * r, bar_b_vv0.data(), raw_m.data(),
                           bar_l_fit_pair.data(), 1.0, 1.0, plan);
          std::vector<double> bar_raw_m(m * r * r, 0.0);
          tensor::cpu_gemm('T', 'N', m, r * r, m, l_ptr, bar_b_vv0.data(), bar_raw_m.data(), 1.0,
                           0.0, plan);
          std::vector<double> bar_c_pno(nbf * r, 0.0);
          pullback_local_3c_vv(ref, c_pno, r, c_pno, r, sp.fit.active_aux, bar_raw_m, bar_c_pno,
                               bar_c_pno, cot_out->bar_3c_ao_extra, plan, flops_acc);
          tensor::cpu_gemm('N', 'T', nbf, n_vir, r, bar_c_pno.data(), sp.q_pno.data(),
                           cot_out->bar_c_vir.data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, r, nbf, st.c_vir->data(), bar_c_pno.data(),
                           pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
        }
        if (!sp.fit.use_global_df) {
          std::vector<double> bar_w_act;
          pullback_local_fit_factor(sp.fit, naux, bar_l_fit_pair, cot_out->bar_j_ao_extra,
                                    cot_out->bar_w_metric_extra, cot_out->bar_p_proj_extra,
                                    cot_out->bar_j_kept_extra, bar_w_act, plan, flops_acc);
          for (std::size_t a = 0; a < m; ++a) {
            const std::size_t p = sp.fit.active_aux[a];
            const std::size_t atom = static_cast<std::size_t>((*st.aux_atoms)[p]);
            const double wi = (*st.w_fit_atom)[sp.i * n_atoms + atom];
            const double wj = (*st.w_fit_atom)[sp.j * n_atoms + atom];
            cot_out->bar_w_fit_atom[sp.i * n_atoms + atom] += bar_w_act[a] * (1.0 - wj);
            cot_out->bar_w_fit_atom[sp.j * n_atoms + atom] += bar_w_act[a] * (1.0 - wi);
          }
        }
      }
    }
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.3: F_oo, -df_oo^T T1, F_vv_pairs, xa_q/xb_q, r1_dress, bt_oo*x_k, df_oo,
  //                   x_k_vir, f_t*u2, f_t[vo]!
  // --------------------------------------------------------------------------------------------
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      bar_f_t[k * n_mo + i] += bar_f_oo[k * n_occ + i];
      bar_df_oo[k * n_occ + i] += bar_f_oo[k * n_occ + i];
    }
  }
  // r1 -= df_oo^T * t1 -> bar_df_oo -= t1 * bar_r1^T, bar_t1 -= df_oo * bar_r1
  // (always include bar_t1 -= df_oo * bar_r1 even at t1==0 for exact Jacobian!).
  tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, c.df_oo.data(), bar_r1_in.data(),
                   bar_t1_out.data(), -1.0, 1.0, plan);
  if (c.t1_nonzero) {
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, t1.data(), bar_r1_in.data(), bar_df_oo.data(),
                     -1.0, 1.0, plan);
  }

  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;

      if (k == sp.i || k == sp.j) {
        std::vector<double> bar_xp(naux * r, 0.0);
        if (k == sp.i) {
          for (std::size_t u = 0; u < naux * r; ++u) bar_xp[u] += bar_xa_q[pid][u];
        }
        if (k == sp.j) {
          for (std::size_t u = 0; u < naux * r; ++u) bar_xp[u] += bar_xb_q[pid][u];
        }
        tensor::cpu_gemm('N', 'T', naux, n_vir, r, bar_xp.data(), sp.q_pno.data(),
                         bar_x_k_vir[k].data(), 1.0, 1.0, plan);
        if (need_integral_vjp) {
          tensor::cpu_gemm('T', 'N', n_vir, r, naux, c.x_k_vir[k].data(), bar_xp.data(),
                           pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
        }
      }

      // Reverse fvv_update via compiler-generated run_sparse_cc_pair_fvv_update_vjp_cpu!
      std::vector<double> b_kp(naux * r, 0.0);
      tensor::cpu_gemm('N', 'N', naux, r, n_vir, b_ov_by_occ[k].data(), sp.q_pno.data(),
                       b_kp.data(), 1.0, 0.0, plan);
      const std::size_t req_fvvv =
          sparse_aot::sparse_cc_pair_fvv_update_vjp_arena_elements(naux, 1, r, n_vir);
      ensure_arena(aot_arena, req_fvvv);
      const auto fvvv = sparse_aot::run_sparse_cc_pair_fvv_update_vjp_cpu(
          naux, 1, r, n_vir,
          sparse_aot::sparse_cc_pair_fvv_update_vjp_Inputs{.b_ov_kp = b_kp.data(),
                                                           .bar_dfvv_p = bar_f_vv_pairs[pid].data(),
                                                           .s_qp = sp.q_pno.data(),
                                                           .x_q = c.x_k_vir[k].data()},
          aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
      flops_acc += sparse_aot::sparse_cc_pair_fvv_update_vjp_contraction_work(naux, 1, r, n_vir);
      for (std::size_t u = 0; u < naux * n_vir; ++u) bar_x_k_vir[k][u] += fvvv.bar_x_q[u];
      if (need_integral_vjp) {
        for (std::size_t u = 0; u < n_vir * r; ++u) {
          pno_adj_out->bar_q_pno[pid][u] += fvvv.bar_s_qp[u];
        }
        tensor::cpu_gemm('T', 'N', n_vir, r, naux, b_ov_by_occ[k].data(), fvvv.bar_b_ov_kp,
                         pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
        std::vector<double> bar_bk(naux * n_vir, 0.0);
        tensor::cpu_gemm('N', 'T', naux, n_vir, r, fvvv.bar_b_ov_kp, sp.q_pno.data(), bar_bk.data(),
                         1.0, 0.0, plan);
        for (std::size_t p = 0; p < naux; ++p) {
          double* dst = cot_out->bar_b_ov.data() + (p * n_occ + k) * n_vir;
          for (std::size_t a = 0; a < n_vir; ++a) dst[a] += bar_bk[p * n_vir + a];
        }
      }
    }

    // Reverse r1_dress via compiler-generated run_sparse_cc_pair_r1_dress_vjp_cpu!
    const std::size_t req_r1v =
        sparse_aot::sparse_cc_pair_r1_dress_vjp_arena_elements(naux, 1, n_vir, n_vir);
    ensure_arena(aot_arena, req_r1v);
    const auto r1v = sparse_aot::run_sparse_cc_pair_r1_dress_vjp_cpu(
        naux, 1, n_vir, n_vir,
        sparse_aot::sparse_cc_pair_r1_dress_vjp_Inputs{.bar_r1_i = bar_r1_in.data() + k * n_vir,
                                                       .bt_vv_pi = b_vv.data(),
                                                       .x_pno = c.x_k_vir[k].data()},
        aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
    flops_acc += sparse_aot::sparse_cc_pair_r1_dress_vjp_contraction_work(naux, 1, n_vir, n_vir);
    for (std::size_t u = 0; u < naux * n_vir; ++u) bar_x_k_vir[k][u] += r1v.bar_x_pno[u];
    if (need_integral_vjp) {
      for (std::size_t u = 0; u < naux * vv; ++u) cot_out->bar_b_vv[u] += r1v.bar_bt_vv_pi[u];
    }

    // Reverse r1 -= bt_oo_k^T * x_k_vir -> bar_bt_oo_k -= x_k_vir * bar_r1^T,
    //                                      bar_x_k_vir -= bt_oo_k * bar_r1.
    std::vector<double> bt_oo_k(naux * n_occ, 0.0), bar_bt_oo_k(naux * n_occ, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      std::copy_n(c.bt_oo.data() + p * oo + k * n_occ, n_occ, bt_oo_k.data() + p * n_occ);
    }
    tensor::cpu_gemm('N', 'T', naux, n_occ, n_vir, c.x_k_vir[k].data(), bar_r1_in.data(),
                     bar_bt_oo_k.data(), -1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', naux, n_vir, n_occ, bt_oo_k.data(), bar_r1_in.data(),
                     bar_x_k_vir[k].data(), -1.0, 1.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        bar_bt_oo[p * oo + k * n_occ + i] += bar_bt_oo_k[p * n_occ + i];
      }
    }

    // Reverse df_oo[m, k] = <b_ov_by_occ[m], x_k_vir[k]>.
    for (std::size_t m = 0; m < n_occ; ++m) {
      const double bdf = bar_df_oo[m * n_occ + k];
      if (bdf == 0.0) continue;
      for (std::size_t u = 0; u < naux * n_vir; ++u) {
        bar_x_k_vir[k][u] += bdf * b_ov_by_occ[m][u];
      }
      if (need_integral_vjp) {
        for (std::size_t p = 0; p < naux; ++p) {
          double* dst = cot_out->bar_b_ov.data() + (p * n_occ + m) * n_vir;
          const double* xk = c.x_k_vir[k].data() + p * n_vir;
          for (std::size_t a = 0; a < n_vir; ++a) dst[a] += bdf * xk[a];
        }
      }
    }

    // Reverse x_k_vir[k] = sum_l x_pair * Q_q^T -> bar_x_pair_ij/ji, bar_q_pno.
    for (std::size_t l : (*st.cc_neighbors)[k]) {
      const std::size_t qid = (*st.cc_pair_lookup)[k * n_occ + l];
      if (qid == kInvalidPair) continue;
      const bool use_ij = (k <= l);
      const auto& x_blk = use_ij ? c.x_pair_ij[qid] : c.x_pair_ji[qid];
      if (x_blk.empty()) continue;
      auto& bar_x_blk = use_ij ? bar_x_pair_ij[qid] : bar_x_pair_ji[qid];
      const std::size_t rq = pairs[qid].r_pno;
      tensor::cpu_gemm('N', 'N', naux, rq, n_vir, bar_x_k_vir[k].data(), pairs[qid].q_pno.data(),
                       bar_x_blk.data(), 1.0, 1.0, plan);
      if (need_integral_vjp) {
        tensor::cpu_gemm('T', 'N', n_vir, rq, naux, bar_x_k_vir[k].data(), x_blk.data(),
                         pno_adj_out->bar_q_pno[qid].data(), 1.0, 1.0, plan);
      }
    }
  }

  // Reverse f_vv_pairs[pid] = Q_p^T * F_t[vv] * Q_p -> bar_f_t[vv], bar_q_pno.
  std::vector<double> f_t_vv(vv, 0.0), bar_f_t_vv(vv, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      f_t_vv[a * n_vir + b] = c.f_t[(n_occ + a) * n_mo + (n_occ + b)];
    }
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    std::vector<double> qb(n_vir * r, 0.0);
    tensor::cpu_gemm('N', 'N', n_vir, r, r, sp.q_pno.data(), bar_f_vv_pairs[pid].data(), qb.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_vir, n_vir, r, qb.data(), sp.q_pno.data(), bar_f_t_vv.data(), 1.0,
                     1.0, plan);
    if (need_integral_vjp) {
      std::vector<double> fq(n_vir * r, 0.0), ftq(n_vir * r, 0.0);
      tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, f_t_vv.data(), sp.q_pno.data(), fq.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', n_vir, r, r, fq.data(), bar_f_vv_pairs[pid].data(),
                       pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, r, n_vir, f_t_vv.data(), sp.q_pno.data(), ftq.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', n_vir, r, r, ftq.data(), bar_f_vv_pairs[pid].data(),
                       pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      bar_f_t[(n_occ + a) * n_mo + (n_occ + b)] += bar_f_t_vv[a * n_vir + b];
    }
  }

  // Reverse r1 += Q_p * u_ij * (Q_p^T f_t[occ_b, vir]) & r1 += f_t[vo].
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0 || pair_cc_weight(sp) <= 0.0) continue;
    std::vector<double> t_c;
    build_coupled_t2(sp, t_c);
    std::vector<double> u_ij(r * r, 0.0), bar_u_ij(r * r, 0.0);
    for (std::size_t a = 0; a < r; ++a) {
      for (std::size_t b = 0; b < r; ++b) u_ij[a * r + b] = 2.0 * t_c[a * r + b] - t_c[b * r + a];
    }
    auto rev_ft_u2 = [&](std::size_t occ_a, std::size_t occ_b, bool trans_u) {
      std::vector<double> f_b(n_vir, 0.0), fq(r, 0.0), ufq(r, 0.0);
      for (std::size_t b = 0; b < n_vir; ++b) f_b[b] = c.f_t[occ_b * n_mo + (n_occ + b)];
      tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), f_b.data(), fq.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv(trans_u ? 'T' : 'N', r, r, u_ij.data(), fq.data(), ufq.data(), 1.0, 0.0,
                       plan);
      const double* br1 = bar_r1_in.data() + occ_a * n_vir;
      std::vector<double> bar_ufq(r, 0.0), bar_fq(r, 0.0), bar_fb(n_vir, 0.0);
      tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), br1, bar_ufq.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv(trans_u ? 'N' : 'T', r, r, u_ij.data(), bar_ufq.data(), bar_fq.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), bar_fq.data(), bar_fb.data(), 1.0, 0.0,
                       plan);
      for (std::size_t b = 0; b < n_vir; ++b) bar_f_t[occ_b * n_mo + (n_occ + b)] += bar_fb[b];
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          if (!trans_u) {
            bar_u_ij[a * r + b] += bar_ufq[a] * fq[b];
          } else {
            bar_u_ij[b * r + a] += bar_ufq[a] * fq[b];
          }
        }
      }
      if (need_integral_vjp) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t col = 0; col < r; ++col) {
            pno_adj_out->bar_q_pno[pid][a * r + col] += br1[a] * ufq[col] + f_b[a] * bar_fq[col];
          }
        }
      }
    };
    rev_ft_u2(sp.i, sp.j, false);
    if (sp.i != sp.j) rev_ft_u2(sp.j, sp.i, true);
    std::vector<double> bar_tc(r * r, 0.0);
    for (std::size_t a = 0; a < r; ++a) {
      for (std::size_t b = 0; b < r; ++b) {
        bar_tc[a * r + b] = 2.0 * bar_u_ij[a * r + b] - bar_u_ij[b * r + a];
      }
    }
    accum_bar_tc(pid, bar_tc.data(), false);
  }
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      bar_f_t[(n_occ + a) * n_mo + i] += bar_r1_in[i * n_vir + a];
    }
  }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.2: x_pair_ij/ji via run_sparse_cc_pair_x_block_vjp_{cpu,cuda}!
  // --------------------------------------------------------------------------------------------
#if GENERATIVEQC_HAS_CUDA
  if (options.use_cuda) {
    struct XDirJob {
      std::size_t pid{0};
      std::size_t occ_b{0};
      std::vector<double> bq;
      std::vector<double> zero_x;
      std::vector<double> t_c;
      std::vector<double> bar_b_ov_q;
      std::vector<double> bar_t_c;
    };
    std::vector<XDirJob> jobs;
    jobs.reserve(2 * n_pairs);
    std::vector<SparseCudaXBlockVjpItem> xv_items;
    xv_items.reserve(2 * n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0 || pair_cc_weight(sp) <= 0.0) continue;
      auto push_job = [&](std::size_t occ_b, bool is_dir) {
        XDirJob jb{};
        jb.pid = pid;
        jb.occ_b = occ_b;
        jb.bq.assign(naux * r, 0.0);
        jb.zero_x.assign(naux * r, 0.0);
        build_coupled_t2(sp, jb.t_c);
        tensor::cpu_gemm('N', 'N', naux, r, n_vir, b_ov_by_occ[occ_b].data(), sp.q_pno.data(),
                         jb.bq.data(), 1.0, 0.0, plan);
        jb.bar_b_ov_q.assign(naux * r, 0.0);
        jb.bar_t_c.assign(r * r, 0.0);
        jobs.push_back(std::move(jb));
        auto& ref_j = jobs.back();
        xv_items.push_back(SparseCudaXBlockVjpItem{
            .n_aux = naux,
            .r = r,
            .b_ov_q = ref_j.bq.data(),
            .bar_x_dir = is_dir ? bar_x_pair_ij[pid].data() : ref_j.zero_x.data(),
            .bar_x_rev = is_dir ? ref_j.zero_x.data() : bar_x_pair_ji[pid].data(),
            .t_c = ref_j.t_c.data(),
            .bar_b_ov_q_out = ref_j.bar_b_ov_q.data(),
            .bar_t_c_out = ref_j.bar_t_c.data(),
        });
      };
      push_job(sp.j, true);
      if (sp.i != sp.j) push_job(sp.i, false);
    }
    flops_acc += run_sparse_dlpno_x_block_vjp_batch_cuda(
        xv_items, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
    for (const auto& jb : jobs) {
      const auto& sp = pairs[jb.pid];
      const std::size_t r = sp.r_pno;
      accum_bar_tc(jb.pid, jb.bar_t_c.data(), false);
      if (need_integral_vjp) {
        tensor::cpu_gemm('T', 'N', n_vir, r, naux, b_ov_by_occ[jb.occ_b].data(),
                         jb.bar_b_ov_q.data(), pno_adj_out->bar_q_pno[jb.pid].data(), 1.0, 1.0,
                         plan);
        std::vector<double> bar_bo(naux * n_vir, 0.0);
        tensor::cpu_gemm('N', 'T', naux, n_vir, r, jb.bar_b_ov_q.data(), sp.q_pno.data(),
                         bar_bo.data(), 1.0, 0.0, plan);
        for (std::size_t p = 0; p < naux; ++p) {
          double* dst = cot_out->bar_b_ov.data() + (p * n_occ + jb.occ_b) * n_vir;
          for (std::size_t a = 0; a < n_vir; ++a) dst[a] += bar_bo[p * n_vir + a];
        }
      }
    }
  } else
#endif
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0 || pair_cc_weight(sp) <= 0.0) continue;
      std::vector<double> t_c;
      build_coupled_t2(sp, t_c);
      std::vector<double> zero_x(naux * r, 0.0), bq(naux * r, 0.0);

      auto rev_x_dir = [&](std::size_t occ_b, const std::vector<double>& bar_x_dir,
                           const std::vector<double>& bar_x_rev) {
        tensor::cpu_gemm('N', 'N', naux, r, n_vir, b_ov_by_occ[occ_b].data(), sp.q_pno.data(),
                         bq.data(), 1.0, 0.0, plan);
        const std::size_t req_xv =
            sparse_aot::sparse_cc_pair_x_block_vjp_arena_elements(naux, 1, r, 1);
        ensure_arena(aot_arena, req_xv);
        const auto xv = sparse_aot::run_sparse_cc_pair_x_block_vjp_cpu(
            naux, 1, r, 1,
            sparse_aot::sparse_cc_pair_x_block_vjp_Inputs{.b_ov_q = bq.data(),
                                                          .bar_x_dir = bar_x_dir.data(),
                                                          .bar_x_rev = bar_x_rev.data(),
                                                          .t_c = t_c.data()},
            aot_arena.data(), aot_arena.size(), &dispatch_sparse_aot_gemm);
        flops_acc += sparse_aot::sparse_cc_pair_x_block_vjp_contraction_work(naux, 1, r, 1);
        accum_bar_tc(pid, xv.bar_t_c, false);
        if (need_integral_vjp) {
          tensor::cpu_gemm('T', 'N', n_vir, r, naux, b_ov_by_occ[occ_b].data(), xv.bar_b_ov_q,
                           pno_adj_out->bar_q_pno[pid].data(), 1.0, 1.0, plan);
          std::vector<double> bar_bo(naux * n_vir, 0.0);
          tensor::cpu_gemm('N', 'T', naux, n_vir, r, xv.bar_b_ov_q, sp.q_pno.data(), bar_bo.data(),
                           1.0, 0.0, plan);
          for (std::size_t p = 0; p < naux; ++p) {
            double* dst = cot_out->bar_b_ov.data() + (p * n_occ + occ_b) * n_vir;
            for (std::size_t a = 0; a < n_vir; ++a) dst[a] += bar_bo[p * n_vir + a];
          }
        }
      };
      rev_x_dir(sp.j, bar_x_pair_ij[pid], zero_x);
      if (sp.i != sp.j) rev_x_dir(sp.i, zero_x, bar_x_pair_ji[pid]);
    }

  // --------------------------------------------------------------------------------------------
  // Reverse Step 4.1: f_t, bt_vo, bt_oo -> bar_t1_out, bar_b_oo, bar_b_ov, bar_b_vv, bar_f_loc!
  // --------------------------------------------------------------------------------------------
  // 4.1c: f_t[vv] += j_vv = b_vv^T c2 - t1^T (b_ov^T c2)
  std::vector<double> bar_j_vv(vv, 0.0), bar_c2(naux, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      bar_j_vv[a * n_vir + b] = bar_f_t[(n_occ + a) * n_mo + (n_occ + b)];
    }
  }
  tensor::cpu_gemv('N', naux, vv, b_vv.data(), bar_j_vv.data(), bar_c2.data(), 1.0, 0.0, plan);
  if (need_integral_vjp) {
    for (std::size_t p = 0; p < naux; ++p) {
      const double c2 = c.c2_vec[p];
      double* dst = cot_out->bar_b_vv.data() + p * vv;
      for (std::size_t u = 0; u < vv; ++u) dst[u] += c2 * bar_j_vv[u];
    }
  }
  // Always compute j_ov = b_ov^T c2 so bar_t1 -= j_ov * bar_j_vv^T is exact even at t1==0!
  std::vector<double> j_ov(ov, 0.0);
  tensor::cpu_gemv('T', naux, ov, b_ov.data(), c.c2_vec.data(), j_ov.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n_occ, n_vir, n_vir, j_ov.data(), bar_j_vv.data(), bar_t1_out.data(),
                   -1.0, 1.0, plan);
  if (c.t1_nonzero) {
    std::vector<double> bar_j_ov(ov, 0.0);
    tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_vir, t1.data(), bar_j_vv.data(), bar_j_ov.data(),
                     -1.0, 0.0, plan);
    tensor::cpu_gemv('N', naux, ov, b_ov.data(), bar_j_ov.data(), bar_c2.data(), 1.0, 1.0, plan);
    if (need_integral_vjp) {
      for (std::size_t p = 0; p < naux; ++p) {
        const double c2 = c.c2_vec[p];
        double* dst = cot_out->bar_b_ov.data() + p * ov;
        for (std::size_t u = 0; u < ov; ++u) dst[u] += c2 * bar_j_ov[u];
      }
    }
  }

  // Reverse f_t Coulomb + exchange loop over p.
  std::vector<double> bt_col_o(n_mo * n_occ, 0.0), bt_row_o(n_occ * n_mo, 0.0);
  std::vector<double> bar_col_o(n_mo * n_occ, 0.0), bar_row_o(n_occ * n_mo, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double* boo = c.bt_oo.data() + p * oo;
    const double* bov = b_ov.data() + p * ov;
    const double* bvo = c.bt_vo.data() + p * ov;
    const double c2 = c.c2_vec[p];
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        bt_col_o[i * n_occ + j] = boo[i * n_occ + j];
        bt_row_o[i * n_mo + j] = boo[i * n_occ + j];
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        bt_row_o[i * n_mo + (n_occ + a)] = bov[i * n_vir + a];
        bt_col_o[(n_occ + a) * n_occ + i] = bvo[a * n_occ + i];
      }
    }
    // f_t -= bt_col_o * bt_row_o
    tensor::cpu_gemm('N', 'T', n_mo, n_occ, n_mo, bar_f_t.data(), bt_row_o.data(), bar_col_o.data(),
                     -1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_occ, n_mo, n_mo, bt_col_o.data(), bar_f_t.data(), bar_row_o.data(),
                     -1.0, 0.0, plan);
    double bc2 = bar_c2[p];
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        bc2 += bar_f_t[i * n_mo + j] * boo[i * n_occ + j];
        bar_bt_oo[p * oo + i * n_occ + j] +=
            c2 * bar_f_t[i * n_mo + j] + bar_col_o[i * n_occ + j] + bar_row_o[i * n_mo + j];
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        bc2 += bar_f_t[i * n_mo + (n_occ + a)] * bov[i * n_vir + a] +
               bar_f_t[(n_occ + a) * n_mo + i] * bvo[a * n_occ + i];
        bar_bt_vo[p * ov + a * n_occ + i] +=
            c2 * bar_f_t[(n_occ + a) * n_mo + i] + bar_col_o[(n_occ + a) * n_occ + i];
        if (need_integral_vjp) {
          cot_out->bar_b_ov[p * ov + i * n_vir + a] +=
              c2 * bar_f_t[i * n_mo + (n_occ + a)] + bar_row_o[i * n_mo + (n_occ + a)];
        }
      }
    }
    for (std::size_t k = 0; k < n_occ; ++k) bar_bt_oo[p * oo + k * n_occ + k] += 2.0 * bc2;
  }

  // Reverse f_t = l_bra^T * h_eff * l_ket -> bar_l_bra, bar_l_ket, bar_h_eff.
  std::vector<double> hl(n_mo * n_mo, 0.0), lth(n_mo * n_mo, 0.0);
  std::vector<double> bar_l_bra(n_mo * n_mo, 0.0), bar_l_ket(n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, h_eff.data(), c.l_ket.data(), hl.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, hl.data(), bar_f_t.data(), bar_l_bra.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), h_eff.data(), lth.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, lth.data(), bar_f_t.data(), bar_l_ket.data(), 1.0,
                   0.0, plan);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      bar_t1_out[i * n_vir + a] +=
          -bar_l_bra[i * n_mo + (n_occ + a)] + bar_l_ket[(n_occ + a) * n_mo + i];
    }
  }
  if (need_integral_vjp) {
    // bar_h_eff = l_bra * bar_f_t * l_ket^T; h_eff = f_loc - sum_P (2 tr(b_oo) b - b_o b_o).
    std::vector<double> lb_bf(n_mo * n_mo, 0.0), bar_h_eff(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), bar_f_t.data(), lb_bf.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, lb_bf.data(), c.l_ket.data(), bar_h_eff.data(),
                     1.0, 0.0, plan);
    for (std::size_t u = 0; u < n_mo * n_mo; ++u) cot_out->bar_f_loc[u] += bar_h_eff[u];

    // Pull back -sum_P (2 tr(b_oo) b_all - b_o * b_o^T) from bar_h_eff into bar_b_oo, bar_b_ov,
    // bar_b_vv!
    std::vector<double> bo_col(n_mo * n_occ, 0.0), bar_bo_col(n_mo * n_occ, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* boo = st.b_oo->data() + p * oo;
      const double* bov = b_ov.data() + p * ov;
      const double* bvv = b_vv.data() + p * vv;
      double tr = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) tr += boo[k * n_occ + k];
      const double c2 = 2.0 * tr;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) bo_col[i * n_occ + j] = boo[i * n_occ + j];
        for (std::size_t a = 0; a < n_vir; ++a)
          bo_col[(n_occ + a) * n_occ + i] = bov[i * n_vir + a];
      }
      // h_eff += +bo_col * bo_col^T (since h_eff = f_loc - (2 tr b - bo_col bo_col^T))
      tensor::cpu_gemm('N', 'N', n_mo, n_occ, n_mo, bar_h_eff.data(), bo_col.data(),
                       bar_bo_col.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_occ, n_mo, bar_h_eff.data(), bo_col.data(),
                       bar_bo_col.data(), 1.0, 1.0, plan);
      double bc2_h = 0.0;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          bc2_h -= bar_h_eff[i * n_mo + j] * boo[i * n_occ + j];
          cot_out->bar_b_oo[p * oo + i * n_occ + j] +=
              -c2 * bar_h_eff[i * n_mo + j] + bar_bo_col[i * n_occ + j];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double h_ov = bar_h_eff[i * n_mo + (n_occ + a)] + bar_h_eff[(n_occ + a) * n_mo + i];
          bc2_h -= h_ov * bov[i * n_vir + a];
          cot_out->bar_b_ov[p * ov + i * n_vir + a] +=
              -c2 * h_ov + bar_bo_col[(n_occ + a) * n_occ + i];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          bc2_h -= bar_h_eff[(n_occ + a) * n_mo + (n_occ + b)] * bvv[a * n_vir + b];
          cot_out->bar_b_vv[p * vv + a * n_vir + b] +=
              -c2 * bar_h_eff[(n_occ + a) * n_mo + (n_occ + b)];
        }
      }
      for (std::size_t k = 0; k < n_occ; ++k)
        cot_out->bar_b_oo[p * oo + k * n_occ + k] += 2.0 * bc2_h;
    }
  }

  // Reverse bt_vo = b_ov^T + b_vv * t1^T - t1^T * bt_oo.
  for (std::size_t p = 0; p < naux; ++p) {
    const double* bbvo = bar_bt_vo.data() + p * ov;
    // Always differentiate wrt t1 (even when t1==0):
    //   bar_t1 += bbvo^T * b_vv - bt_oo * bbvo^T
    tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_vir, bbvo, b_vv.data() + p * vv, bar_t1_out.data(),
                     1.0, 1.0, plan);
    tensor::cpu_gemm('N', 'T', n_occ, n_vir, n_occ, c.bt_oo.data() + p * oo, bbvo,
                     bar_t1_out.data(), -1.0, 1.0, plan);
    if (c.t1_nonzero) {
      tensor::cpu_gemm('N', 'N', n_occ, n_occ, n_vir, t1.data(), bbvo, bar_bt_oo.data() + p * oo,
                       -1.0, 1.0, plan);
      if (need_integral_vjp) {
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_occ, bbvo, t1.data(),
                         cot_out->bar_b_vv.data() + p * vv, 1.0, 1.0, plan);
      }
    }
    if (need_integral_vjp) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          cot_out->bar_b_ov[p * ov + i * n_vir + a] += bbvo[a * n_occ + i];
        }
      }
    }
  }

  // Reverse bt_oo = b_oo + b_ov * t1^T.
  for (std::size_t p = 0; p < naux; ++p) {
    const double* bboo = bar_bt_oo.data() + p * oo;
    // Always differentiate wrt t1: bar_t1[j, a] += sum_i bboo[i, j] * b_ov[i, a] = bboo^T * b_ov.
    tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_occ, bboo, b_ov.data() + p * ov, bar_t1_out.data(),
                     1.0, 1.0, plan);
    if (need_integral_vjp) {
      for (std::size_t u = 0; u < oo; ++u) cot_out->bar_b_oo[p * oo + u] += bboo[u];
      if (c.t1_nonzero) {
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, bboo, t1.data(),
                         cot_out->bar_b_ov.data() + p * ov, 1.0, 1.0, plan);
      }
    }
  }
}

/** Solve the sparse CCSD Lambda linear system (dF/dT)^T * Lambda + (rhs_t1, rhs_t2) = 0
 *  via Pulay DIIS and perform ONE full integral/PNO/domain VJP pass! */
void solve_sparse_ccsd_lambda_and_pullback(
    const SparseReverseState& st, const SparseDlpnoOptions& options,
    const SparseCcsdForwardCache* global_c, const SparseLocalCcForwardCache* local_c,
    const std::vector<double>& rhs_t1, const std::vector<std::vector<double>>& rhs_t2,
    SparseCcsdAdjointOut& pno_adj, SparseOrbitalDomainCotangents& cot, std::size_t& lam_iters_out,
    double& lam_rms_out, std::size_t& flops_acc
#if GENERATIVEQC_HAS_CUDA
    ,
    SparseCudaTelemetry* rev_cuda_tel = nullptr
#endif
) {
  const auto& r1_ref = st.use_cc_lfit ? local_c->r1 : global_c->r1;
  const auto& r2_ref = st.use_cc_lfit ? local_c->r2_pno : global_c->r2_pno;
  const auto& plan = options.linalg_plan;
  const auto& pairs = *st.pairs;
  const std::size_t n_pairs = pairs.size();
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_mo = st.n_mo;
  const std::size_t ov = n_occ * n_vir;
  const bool use_singles_filter =
      options.filter_singles && (options.mode != SmoothPnoMode::FullCanonical);

  std::vector<std::size_t> t2_offsets(n_pairs, 0);
  std::size_t t2_packed_len = 0;
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    t2_offsets[pid] = t2_packed_len;
    t2_packed_len += pairs[pid].r_pno * pairs[pid].r_pno;
  }

  // Initialize Lambda with Jacobi diagonal guess.
  std::vector<double> lam1(ov, 0.0);
  std::vector<std::vector<double>> lam2(n_pairs);
  for (std::size_t i = 0; i < n_occ; ++i) {
    const double f_ii = (*st.f_loc)[i * n_mo + i];
    const std::size_t pid_ii = (*st.pair_lookup)[i * n_occ + i];
    if (!use_singles_filter) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        lam1[i * n_vir + a] = -rhs_t1[i * n_vir + a] / ((*st.eps_vir)[a] - f_ii);
      }
    } else if (pid_ii == kInvalidPair || pairs[pid_ii].r_pno == 0) {
      for (std::size_t a = 0; a < n_vir; ++a)
        lam1[i * n_vir + a] = -rhs_t1[i * n_vir + a] / options.kappa;
    } else {
      const auto& sp_ii = pairs[pid_ii];
      const std::size_t r = sp_ii.r_pno;
      std::vector<double> rhs_p(r, 0.0), l_p(r, 0.0), rhs_proj(n_vir, 0.0), l_proj(n_vir, 0.0);
      tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), rhs_t1.data() + i * n_vir, rhs_p.data(),
                       1.0, 0.0, plan);
      for (std::size_t p = 0; p < r; ++p) {
        const double w = sp_ii.w_pair * sp_ii.w_pno[p];
        const double gap = std::max(0.05, sp_ii.eps_pno[p] - f_ii);
        l_p[p] = -rhs_p[p] / ((1.0 - w) * options.kappa + w * gap);
      }
      tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), rhs_p.data(), rhs_proj.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), l_p.data(), l_proj.data(), 1.0, 0.0,
                       plan);
      for (std::size_t a = 0; a < n_vir; ++a) {
        lam1[i * n_vir + a] = l_proj[a] - (rhs_t1[i * n_vir + a] - rhs_proj[a]) / options.kappa;
      }
    }
  }
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    lam2[pid].assign(r * r, 0.0);
    if (r == 0) continue;
    const double f_ii = (*st.f_loc)[sp.i * n_mo + sp.i];
    const double f_jj = (*st.f_loc)[sp.j * n_mo + sp.j];
    for (std::size_t a = 0; a < r; ++a) {
      for (std::size_t b = 0; b < r; ++b) {
        const std::size_t idx = a * r + b;
        const double w = (options.mode == SmoothPnoMode::FullCanonical)
                             ? 1.0
                             : (sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b]);
        const double gap = std::max(0.05, sp.eps_pno[a] + sp.eps_pno[b] - f_ii - f_jj);
        lam2[pid][idx] = -rhs_t2[pid][idx] / ((1.0 - w) * options.kappa + w * gap);
      }
    }
  }

  // Helper: map (lam1, lam2) -> weighted (bar_r1, bar_r2) entering R1, R2.
  auto apply_residual_weights =
      [&](const std::vector<double>& l1, const std::vector<std::vector<double>>& l2,
          std::vector<double>& br1, std::vector<std::vector<double>>& br2,
          std::vector<double>& diag_t1, std::vector<std::vector<double>>& diag_t2) {
        br1.assign(ov, 0.0);
        diag_t1.assign(ov, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t pid_ii = (*st.pair_lookup)[i * n_occ + i];
          if (!use_singles_filter) {
            std::copy_n(l1.data() + i * n_vir, n_vir, br1.data() + i * n_vir);
          } else if (pid_ii == kInvalidPair || pairs[pid_ii].r_pno == 0) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              diag_t1[i * n_vir + a] = options.kappa * l1[i * n_vir + a];
            }
          } else {
            const auto& sp_ii = pairs[pid_ii];
            const std::size_t r = sp_ii.r_pno;
            // Forward F1[i] = Q_ii diag((1-w)*kappa) Q_ii^T t1 + (I - Q_ii Q_ii^T) kappa t1
            //                 + Q_ii diag(w) Q_ii^T r1
            std::vector<double> l_p(r, 0.0), wl_p(r, 0.0), kl_p(r, 0.0);
            std::vector<double> l_proj(n_vir, 0.0), wl_v(n_vir, 0.0), kl_v(n_vir, 0.0);
            tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), l1.data() + i * n_vir, l_p.data(),
                             1.0, 0.0, plan);
            for (std::size_t p = 0; p < r; ++p) {
              const double w = sp_ii.w_pair * sp_ii.w_pno[p];
              wl_p[p] = w * l_p[p];
              kl_p[p] = (1.0 - w) * options.kappa * l_p[p];
            }
            tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), l_p.data(), l_proj.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), wl_p.data(), wl_v.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), kl_p.data(), kl_v.data(), 1.0, 0.0,
                             plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              br1[i * n_vir + a] = wl_v[a];
              diag_t1[i * n_vir + a] = kl_v[a] + options.kappa * (l1[i * n_vir + a] - l_proj[a]);
            }
          }
        }
        br2.resize(n_pairs);
        diag_t2.resize(n_pairs);
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = pairs[pid];
          const std::size_t r = sp.r_pno;
          br2[pid].assign(r * r, 0.0);
          diag_t2[pid].assign(r * r, 0.0);
          for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
              const std::size_t idx = a * r + b;
              const double w = (options.mode == SmoothPnoMode::FullCanonical)
                                   ? 1.0
                                   : (sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b]);
              br2[pid][idx] = w * l2[pid][idx];
              diag_t2[pid][idx] = (1.0 - w) * options.kappa * l2[pid][idx];
            }
          }
        }
      };

  std::vector<std::vector<double>> diis_vecs, diis_errs;
  bool converged = false;
  lam_iters_out = 0;
  lam_rms_out = 0.0;
  for (std::size_t iter = 1; iter <= options.ccsd_lambda_max_iterations; ++iter) {
    std::vector<double> br1, diag_t1, bar_t1;
    std::vector<std::vector<double>> br2, diag_t2, bar_t2;
    apply_residual_weights(lam1, lam2, br1, br2, diag_t1, diag_t2);
    if (st.use_cc_lfit) {
      eval_sparse_local_cc_residual_vjp(st, options, *local_c, br1, br2,
                                        /*need_integral_vjp=*/false, bar_t1, bar_t2, nullptr,
                                        nullptr, flops_acc
#if GENERATIVEQC_HAS_CUDA
                                        ,
                                        rev_cuda_tel
#endif
      );
    } else {
      eval_sparse_ccsd_residual_vjp(st, options, *global_c, br1, br2, /*need_integral_vjp=*/false,
                                    bar_t1, bar_t2, nullptr, nullptr, flops_acc
#if GENERATIVEQC_HAS_CUDA
                                    ,
                                    rev_cuda_tel
#endif
      );
    }

    double rsq = 0.0;
    std::vector<double> dlam1(ov, 0.0), lam1_next(ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double f_ii = (*st.f_loc)[i * n_mo + i];
      const std::size_t pid_ii = (*st.pair_lookup)[i * n_occ + i];
      std::vector<double> res_i(n_vir, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        res_i[a] = rhs_t1[i * n_vir + a] + diag_t1[i * n_vir + a] + bar_t1[i * n_vir + a];
        rsq += res_i[a] * res_i[a];
      }
      if (!use_singles_filter) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          dlam1[i * n_vir + a] = -res_i[a] / ((*st.eps_vir)[a] - f_ii);
          lam1_next[i * n_vir + a] = lam1[i * n_vir + a] + dlam1[i * n_vir + a];
        }
      } else if (pid_ii == kInvalidPair || pairs[pid_ii].r_pno == 0) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          dlam1[i * n_vir + a] = -res_i[a] / options.kappa;
          lam1_next[i * n_vir + a] = lam1[i * n_vir + a] + dlam1[i * n_vir + a];
        }
      } else {
        const auto& sp_ii = pairs[pid_ii];
        const std::size_t r = sp_ii.r_pno;
        std::vector<double> rp(r, 0.0), dp(r, 0.0), r_proj(n_vir, 0.0), d_proj(n_vir, 0.0);
        tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), res_i.data(), rp.data(), 1.0, 0.0,
                         plan);
        for (std::size_t p = 0; p < r; ++p) {
          const double w = sp_ii.w_pair * sp_ii.w_pno[p];
          const double gap = std::max(0.05, sp_ii.eps_pno[p] - f_ii);
          dp[p] = -rp[p] / ((1.0 - w) * options.kappa + w * gap);
        }
        tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), rp.data(), r_proj.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), dp.data(), d_proj.data(), 1.0, 0.0,
                         plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          dlam1[i * n_vir + a] = d_proj[a] - (res_i[a] - r_proj[a]) / options.kappa;
          lam1_next[i * n_vir + a] = lam1[i * n_vir + a] + dlam1[i * n_vir + a];
        }
      }
    }

    std::vector<double> lam2_packed(t2_packed_len, 0.0), dlam2_packed(t2_packed_len, 0.0);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      if (r == 0) continue;
      const double f_ii = (*st.f_loc)[sp.i * n_mo + sp.i];
      const double f_jj = (*st.f_loc)[sp.j * n_mo + sp.j];
      const std::size_t off = t2_offsets[pid];
      std::vector<double> res_p(r * r, 0.0);
      for (std::size_t idx = 0; idx < r * r; ++idx) {
        res_p[idx] = rhs_t2[pid][idx] + diag_t2[pid][idx] + bar_t2[pid][idx];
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
          const double w = (options.mode == SmoothPnoMode::FullCanonical)
                               ? 1.0
                               : (sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b]);
          const double gap = std::max(0.05, sp.eps_pno[a] + sp.eps_pno[b] - f_ii - f_jj);
          const double dl = -res_p[idx] / ((1.0 - w) * options.kappa + w * gap);
          dlam2_packed[off + idx] = dl;
          lam2_packed[off + idx] = lam2[pid][idx] + dl;
        }
      }
    }

    const std::size_t total_dof = std::max<std::size_t>(1, ov + t2_packed_len);
    lam_iters_out = iter;
    lam_rms_out = std::sqrt(rsq / static_cast<double>(total_dof));
    if (lam_rms_out < options.ccsd_lambda_tolerance) {
      converged = true;
      break;
    }

    std::vector<double> vec(ov + t2_packed_len, 0.0), err(ov + t2_packed_len, 0.0);
    std::copy_n(lam1_next.data(), ov, vec.data());
    std::copy_n(lam2_packed.data(), t2_packed_len, vec.data() + ov);
    std::copy_n(dlam1.data(), ov, err.data());
    std::copy_n(dlam2_packed.data(), t2_packed_len, err.data() + ov);
    if (diis_vecs.size() == 8) {
      diis_vecs.erase(diis_vecs.begin());
      diis_errs.erase(diis_errs.begin());
    }
    diis_vecs.push_back(std::move(vec));
    diis_errs.push_back(std::move(err));
    lam1 = lam1_next;
    extrapolate_pulay_diis(diis_vecs, diis_errs, lam1, lam2_packed, ov, t2_packed_len);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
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
  if (!converged) {
    throw std::runtime_error("SparseDlpno CCSD Lambda failed to converge: rms=" +
                             std::to_string(lam_rms_out));
  }

  // Final ONE integral/PNO/weight pullback pass at converged (lam1, lam2)!
  std::vector<double> br1, diag_t1, bar_t1_chk;
  std::vector<std::vector<double>> br2, diag_t2, bar_t2_chk;
  apply_residual_weights(lam1, lam2, br1, br2, diag_t1, diag_t2);
  if (st.use_cc_lfit) {
    eval_sparse_local_cc_residual_vjp(st, options, *local_c, br1, br2, /*need_integral_vjp=*/true,
                                      bar_t1_chk, bar_t2_chk, &pno_adj, &cot, flops_acc
#if GENERATIVEQC_HAS_CUDA
                                      ,
                                      rev_cuda_tel
#endif
    );
  } else {
    eval_sparse_ccsd_residual_vjp(st, options, *global_c, br1, br2, /*need_integral_vjp=*/true,
                                  bar_t1_chk, bar_t2_chk, &pno_adj, &cot, flops_acc
#if GENERATIVEQC_HAS_CUDA
                                  ,
                                  rev_cuda_tel
#endif
    );
  }

  // Pull back explicit Step 4.5 weights & T0_pno & Q_ii projections into pno_adj and cot!
  // (a) Singles filter F1 = Q_ii diag((1-w)*kappa) Q_ii^T t1 + (I - Q_ii Q_ii^T) kappa t1
  //                       + Q_ii diag(w) Q_ii^T r1
  if (use_singles_filter) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const std::size_t pid_ii = (*st.pair_lookup)[i * n_occ + i];
      if (pid_ii == kInvalidPair || pairs[pid_ii].r_pno == 0) continue;
      const auto& sp_ii = pairs[pid_ii];
      const std::size_t r = sp_ii.r_pno;
      std::vector<double> l_p(r, 0.0), t1_p(r, 0.0), r1_p(r, 0.0);
      tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), lam1.data() + i * n_vir, l_p.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), st.t1->data() + i * n_vir, t1_p.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), r1_ref.data() + i * n_vir, r1_p.data(),
                       1.0, 0.0, plan);
      for (std::size_t p = 0; p < r; ++p) {
        const double w = sp_ii.w_pair * sp_ii.w_pno[p];
        const double df_dw = l_p[p] * (r1_p[p] - options.kappa * t1_p[p]);
        cot.bar_w_pair[pid_ii] += df_dw * sp_ii.w_pno[p];
        pno_adj.bar_w_pno[pid_ii][p] += df_dw * sp_ii.w_pair;

        // Q_ii derivative from Q_ii diag(w) Q_ii^T (r1 - kappa t1):
        // Note: (1-w)*kappa*Q Q^T + (I - Q Q^T)*kappa = kappa*I - w*kappa*Q Q^T!
        // So the ENTIRE Q_ii-dependent part of <lam1, F1> is simply:
        //   sum_p w_p * (lam1^T q_p) * (q_p^T (r1 - kappa * t1))!
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double d_a = r1_ref[i * n_vir + a] - options.kappa * (*st.t1)[i * n_vir + a];
          const double l_a = lam1[i * n_vir + a];
          pno_adj.bar_q_pno[pid_ii][a * r + p] +=
              w * (l_a * (r1_p[p] - options.kappa * t1_p[p]) + d_a * l_p[p]);
        }
      }
    }
  }
  // (b) Doubles residual F2 = (1 - w) * kappa * (t2 - t0) + w * r2
  for (std::size_t pid = 0; pid < n_pairs; ++pid) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    if (r == 0) continue;
    for (std::size_t a = 0; a < r; ++a) {
      for (std::size_t b = 0; b < r; ++b) {
        const std::size_t idx = a * r + b;
        const double w = (options.mode == SmoothPnoMode::FullCanonical)
                             ? 1.0
                             : (sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b]);
        const double lv = lam2[pid][idx];
        // bar_t0_pno += -(1 - w) * kappa * lv
        pno_adj.bar_t0_pno[pid][idx] += -(1.0 - w) * options.kappa * lv;
        if (options.mode != SmoothPnoMode::FullCanonical) {
          const double df_dw =
              lv * (r2_ref[pid][idx] - options.kappa * (sp.t2_pno[idx] - sp.t0_pno[idx]));
          pno_adj.bar_w_cc_pair[pid] += df_dw * sp.w_pno[a] * sp.w_pno[b];
          pno_adj.bar_w_pno[pid][a] += df_dw * sp.w_cc_pair * sp.w_pno[b];
          pno_adj.bar_w_pno[pid][b] += df_dw * sp.w_cc_pair * sp.w_pno[a];
        }
      }
    }
  }
}

/** Forward rectangular 3-leg transform: Y[a,b,c] += scale * sum_{p,q,s} S[a,p] S[b,q] S[c,s]
 * X_perm[p,q,s], where X_perm[p,q,s] = src_q[idx] with idx[perm[0]]=p, idx[perm[1]]=q,
 * idx[perm[2]]=s. */
void forward_rect_3leg(const std::vector<double>& s_mat, std::size_t rt, std::size_t rq,
                       const std::vector<double>& src_q, const int perm[3], double scale,
                       std::vector<double>& y_out, const tensor::CpuLinalgPlan& plan,
                       std::size_t& flops_acc) {
  if (rt == 0 || rq == 0) return;
  const std::size_t rq2 = rq * rq, rq3 = rq2 * rq;
  const std::size_t rt2 = rt * rt;
  std::vector<double> x_perm(rq3, 0.0);
  std::size_t s_idx[3];
  for (std::size_t p = 0; p < rq; ++p) {
    s_idx[perm[0]] = p;
    for (std::size_t q = 0; q < rq; ++q) {
      s_idx[perm[1]] = q;
      for (std::size_t s = 0; s < rq; ++s) {
        s_idx[perm[2]] = s;
        x_perm[(p * rq + q) * rq + s] = src_q[(s_idx[0] * rq + s_idx[1]) * rq + s_idx[2]];
      }
    }
  }
  std::vector<double> tmp1(rt * rq2, 0.0), tmp2(rt2 * rq, 0.0);
  tensor::cpu_gemm('N', 'N', rt, rq2, rq, s_mat.data(), x_perm.data(), tmp1.data(), 1.0, 0.0, plan);
  for (std::size_t a = 0; a < rt; ++a) {
    tensor::cpu_gemm('N', 'N', rt, rq, rq, s_mat.data(), tmp1.data() + a * rq2,
                     tmp2.data() + a * rt * rq, 1.0, 0.0, plan);
  }
  tensor::cpu_gemm('N', 'T', rt2, rt, rq, tmp2.data(), s_mat.data(), y_out.data(), scale, 1.0,
                   plan);
  flops_acc += 2 * (rt * rq3 + rt2 * rq2 + rt2 * rt * rq);
}

/** Exact reverse-mode VJP of forward_rect_3leg: given bar_y [rt^3], accumulates into
 *  bar_src_q [rq^3] (optional), bar_s_mat [rt, rq] (optional), and returns bar_scale! */
double vjp_rect_3leg(const std::vector<double>& s_mat, std::size_t rt, std::size_t rq,
                     const std::vector<double>& src_q, const int perm[3], double scale,
                     const std::vector<double>& bar_y, std::vector<double>* bar_src_q,
                     std::vector<double>* bar_s_mat, const tensor::CpuLinalgPlan& plan,
                     std::size_t& flops_acc) {
  if (rt == 0 || rq == 0) return 0.0;
  const std::size_t rq2 = rq * rq, rq3 = rq2 * rq;
  const std::size_t rt2 = rt * rt;

  std::vector<double> x_perm(rq3, 0.0);
  std::size_t s_idx[3];
  for (std::size_t p = 0; p < rq; ++p) {
    s_idx[perm[0]] = p;
    for (std::size_t q = 0; q < rq; ++q) {
      s_idx[perm[1]] = q;
      for (std::size_t s = 0; s < rq; ++s) {
        s_idx[perm[2]] = s;
        x_perm[(p * rq + q) * rq + s] = src_q[(s_idx[0] * rq + s_idx[1]) * rq + s_idx[2]];
      }
    }
  }
  // Forward intermediates for bar_scale & bar_s_mat:
  //   t1[a, q, s] = sum_p S[a, p] x_perm[p, q, s]
  //   t2[a, b, s] = sum_q S[b, q] t1[a, q, s]
  //   y_unscaled[a, b, c] = sum_s t2[a, b, s] S[c, s]
  std::vector<double> t1(rt * rq2, 0.0), t2(rt2 * rq, 0.0);
  tensor::cpu_gemm('N', 'N', rt, rq2, rq, s_mat.data(), x_perm.data(), t1.data(), 1.0, 0.0, plan);
  for (std::size_t a = 0; a < rt; ++a) {
    tensor::cpu_gemm('N', 'N', rt, rq, rq, s_mat.data(), t1.data() + a * rq2,
                     t2.data() + a * rt * rq, 1.0, 0.0, plan);
  }
  std::vector<double> bar_t2(rt2 * rq, 0.0);
  tensor::cpu_gemm('N', 'N', rt2, rq, rt, bar_y.data(), s_mat.data(), bar_t2.data(), 1.0, 0.0,
                   plan);
  // bar_scale = <bar_y, y_unscaled> = <bar_t2, t2>!
  double bar_scale = 0.0;
  for (std::size_t u = 0; u < rt2 * rq; ++u) bar_scale += bar_t2[u] * t2[u];

  if (bar_s_mat != nullptr) {
    // Axis 2: bar_s[c, s] += scale * sum_{a, b} bar_y[a, b, c] * t2[a, b, s]
    tensor::cpu_gemm('T', 'N', rt, rq, rt2, bar_y.data(), t2.data(), bar_s_mat->data(), scale, 1.0,
                     plan);
  }
  std::vector<double> bar_t1(rt * rq2, 0.0);
  for (std::size_t a = 0; a < rt; ++a) {
    tensor::cpu_gemm('T', 'N', rq, rq, rt, s_mat.data(), bar_t2.data() + a * rt * rq,
                     bar_t1.data() + a * rq2, 1.0, 0.0, plan);
    if (bar_s_mat != nullptr) {
      // Axis 1: bar_s[b, q] += scale * sum_s bar_t2[a, b, s] * t1[a, q, s]
      tensor::cpu_gemm('N', 'T', rt, rq, rq, bar_t2.data() + a * rt * rq, t1.data() + a * rq2,
                       bar_s_mat->data(), scale, 1.0, plan);
    }
  }
  if (bar_s_mat != nullptr) {
    // Axis 0: bar_s[a, p] += scale * sum_{q, s} bar_t1[a, q, s] * x_perm[p, q, s]
    tensor::cpu_gemm('N', 'T', rt, rq, rq2, bar_t1.data(), x_perm.data(), bar_s_mat->data(), scale,
                     1.0, plan);
  }
  if (bar_src_q != nullptr) {
    std::vector<double> bar_x_perm(rq3, 0.0);
    tensor::cpu_gemm('T', 'N', rq, rq2, rt, s_mat.data(), bar_t1.data(), bar_x_perm.data(), scale,
                     0.0, plan);
    for (std::size_t p = 0; p < rq; ++p) {
      s_idx[perm[0]] = p;
      for (std::size_t q = 0; q < rq; ++q) {
        s_idx[perm[1]] = q;
        for (std::size_t s = 0; s < rq; ++s) {
          s_idx[perm[2]] = s;
          (*bar_src_q)[(s_idx[0] * rq + s_idx[1]) * rq + s_idx[2]] +=
              bar_x_perm[(p * rq + q) * rq + s];
        }
      }
    }
  }
  flops_acc += 2 * (2 * rt * rq3 + 3 * rt2 * rq2 + 2 * rt2 * rt * rq);
  return bar_scale;
}

/** Stage R5: Exact compiler-owned reverse-mode pullback of sparse local (T0) and iterative (T1)
 *  triples using smooth_local_triples_aot::run_smooth_triples_spin_energy_vjp_cpu and
 *  run_smooth_triples_apply_q_vjp_cpu! */
void pullback_sparse_triples(const SparseReverseState& st, const SparseDlpnoOptions& options,
                             SparseCcsdAdjointOut& trip_adj, SparseOrbitalDomainCotangents& cot,
                             std::size_t& t1_lam_iters_out, std::size_t& flops_acc,
                             SparseDlpnoTimingBreakdown* timing_out = nullptr
#if GENERATIVEQC_HAS_CUDA
                             ,
                             SparseCudaTelemetry* rev_cuda_tel = nullptr
#endif
) {
  namespace t_aot = generativeqc::cc::smooth_local_triples_aot;
  const auto& ref = *st.ref;
  const auto& plan = options.linalg_plan;
  const auto& pairs = *st.pairs;
  const auto& triples = *st.triples;
  const std::size_t n_triples = triples.size();
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_mo = st.n_mo;
  const std::size_t nbf = st.nbf;
  const std::size_t naux = st.naux;
  const std::size_t n_atoms = st.n_atoms;
  const std::size_t oo = n_occ * n_occ;
  const auto& t1 = *st.t1;
  const auto& b_oo = *st.b_oo;
  const auto& b_vv = *st.b_vv;
  const auto& b_ov_by_occ = *st.b_ov_by_occ;

  t1_lam_iters_out = 0;
  if (n_triples == 0) return;

  auto pair_cc_weight = [&](const SparsePair& sp) noexcept -> double {
    return (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp.w_cc_pair;
  };
  auto build_coupled_t2 = [&](const SparsePair& sp, std::vector<double>& out) {
    const std::size_t r = sp.r_pno;
    out.assign(r * r, 0.0);
    const double w_p = pair_cc_weight(sp);
    if (r == 0 || w_p <= 0.0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = w_p * sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          out[a * r + b] = wa * sp.w_pno[b] * sp.t2_pno[a * r + b];
        }
      }
    } else {
      for (std::size_t idx = 0; idx < r * r; ++idx) out[idx] = w_p * sp.t2_pno[idx];
    }
  };
  auto accum_bar_tc_trip = [&](std::size_t pid, const double* bar_tc, bool transposed = false) {
    const auto& sp = pairs[pid];
    const std::size_t r = sp.r_pno;
    const double w_p = pair_cc_weight(sp);
    if (r == 0 || w_p <= 0.0) return;
    if (options.mode == SmoothPnoMode::SmoothQuintic) {
      double bw_cc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        const double wa = sp.w_pno[a];
        for (std::size_t b = 0; b < r; ++b) {
          const double wb = sp.w_pno[b];
          const double btc = transposed ? bar_tc[b * r + a] : bar_tc[a * r + b];
          const double t2v = sp.t2_pno[a * r + b];
          trip_adj.bar_t2_pno[pid][a * r + b] += w_p * wa * wb * btc;
          bw_cc += wa * wb * t2v * btc;
          trip_adj.bar_w_pno[pid][a] += w_p * wb * t2v * btc;
          trip_adj.bar_w_pno[pid][b] += w_p * wa * t2v * btc;
        }
      }
      trip_adj.bar_w_cc_pair[pid] += bw_cc;
    } else {
      double bw_cc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          const double btc = transposed ? bar_tc[b * r + a] : bar_tc[a * r + b];
          trip_adj.bar_t2_pno[pid][a * r + b] += w_p * btc;
          if (options.mode != SmoothPnoMode::FullCanonical) bw_cc += sp.t2_pno[a * r + b] * btc;
        }
      }
      if (options.mode != SmoothPnoMode::FullCanonical) trip_adj.bar_w_cc_pair[pid] += bw_cc;
    }
  };

  std::vector<double> t_arena;

  // 1. Direct spin-adapted triples energy VJP via smooth_local_triples_aot!
  std::vector<std::vector<double>> bar_t3_direct(n_triples);
  std::vector<std::vector<double>> bar_w_bar(n_triples);
  std::vector<std::vector<double>> bar_v_bar(n_triples);
  std::vector<std::vector<double>> bar_q_tno(n_triples);
  std::vector<std::vector<double>> bar_eps_tno(n_triples);
  std::vector<std::vector<double>> bar_w_tno_semi(n_triples);
  std::vector<double> bar_w_trip(n_triples, 0.0);

  for (std::size_t tid = 0; tid < n_triples; ++tid) {
    const auto& tr = triples[tid];
    const std::size_t rt = tr.r_tno;
    bar_q_tno[tid].assign(n_vir * rt, 0.0);
    bar_eps_tno[tid].assign(rt, 0.0);
    if (tr.use_smooth_w_tno) bar_w_tno_semi[tid].assign(rt * rt, 0.0);
    if (rt == 0) continue;
    const std::size_t rt3 = rt * rt * rt;
    bar_t3_direct[tid].assign(rt3, 0.0);
    bar_w_bar[tid].assign(rt3, 0.0);
    bar_v_bar[tid].assign(rt3, 0.0);
  }
#if GENERATIVEQC_HAS_CUDA
  if (options.use_cuda && n_triples > 0) {
    std::vector<double> t_energies(n_triples, 0.0);
    std::vector<SparseCudaTriplesSpinEnergyVjpItem> ev_items;
    ev_items.reserve(n_triples);
    for (std::size_t tid = 0; tid < n_triples; ++tid) {
      const auto& tr = triples[tid];
      if (tr.r_tno == 0) continue;
      ev_items.push_back(SparseCudaTriplesSpinEnergyVjpItem{
          .rt = tr.r_tno,
          .bar_energy = tr.mult * tr.w_trip,
          .t3 = tr.t3_block.data(),
          .v3 = tr.v_block.data(),
          .energy_out = &t_energies[tid],
          .bar_t3_out = bar_t3_direct[tid].data(),
          .bar_v3_out = bar_v_bar[tid].data(),
      });
    }
    flops_acc += run_sparse_dlpno_triples_spin_energy_batch_cuda(
        ev_items, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
    for (std::size_t tid = 0; tid < n_triples; ++tid) {
      if (triples[tid].r_tno == 0) continue;
      bar_w_trip[tid] += triples[tid].mult * t_energies[tid];
    }
  } else
#endif
    for (std::size_t tid = 0; tid < n_triples; ++tid) {
      const auto& tr = triples[tid];
      const std::size_t rt = tr.r_tno;
      if (rt == 0) continue;
      const std::size_t rt3 = rt * rt * rt;

      // Primal energy for bar_w_trip[tid] + compiler-generated spin_energy_vjp for (bar_t3,
      // bar_v_bar).
      const std::size_t req_e = t_aot::smooth_triples_spin_energy_arena_elements(rt);
      const std::size_t req_ev = t_aot::smooth_triples_spin_energy_vjp_arena_elements(rt);
      ensure_arena(t_arena, std::max(req_e, req_ev));
      const auto e_out = t_aot::run_smooth_triples_spin_energy_cpu(
          rt,
          t_aot::smooth_triples_spin_energy_Inputs{.t = tr.t3_block.data(), .v = tr.v_block.data()},
          t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
      bar_w_trip[tid] += tr.mult * e_out.energy[0];

      const double bar_e = tr.mult * tr.w_trip;
      const auto ev_out = t_aot::run_smooth_triples_spin_energy_vjp_cpu(
          rt,
          t_aot::smooth_triples_spin_energy_vjp_Inputs{
              .bar_energy = &bar_e, .t = tr.t3_block.data(), .v = tr.v_block.data()},
          t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
      flops_acc += t_aot::smooth_triples_spin_energy_vjp_contraction_work(rt);
      std::copy_n(ev_out.bar_t, rt3, bar_t3_direct[tid].data());
      std::copy_n(ev_out.bar_v, rt3, bar_v_bar[tid].data());
    }

  // 2. Differentiate (T0) or solve iterative (T1) sparse linear adjoint system!
  if (options.triples_model == SmoothTriplesModel::LocalT0) {
    t1_lam_iters_out = 1;
    for (std::size_t tid = 0; tid < n_triples; ++tid) {
      const auto& tr = triples[tid];
      const std::size_t rt = tr.r_tno;
      if (rt == 0) continue;
      const double f_occ = (*st.f_loc)[tr.i * n_mo + tr.i] + (*st.f_loc)[tr.j * n_mo + tr.j] +
                           (*st.f_loc)[tr.k * n_mo + tr.k];
      double bar_focc = 0.0;
      for (std::size_t a = 0; a < rt; ++a) {
        const double ea = tr.eps_tno[a];
        for (std::size_t b = 0; b < rt; ++b) {
          const double eb = tr.eps_tno[b];
          for (std::size_t c = 0; c < rt; ++c) {
            const std::size_t idx = (a * rt + b) * rt + c;
            const double denom = f_occ - ea - eb - tr.eps_tno[c];
            const double bw = bar_t3_direct[tid][idx] / denom;
            const double bd = -bw * tr.t3_block[idx];
            bar_w_bar[tid][idx] += bw;
            bar_focc += bd;
            bar_eps_tno[tid][a] -= bd;
            bar_eps_tno[tid][b] -= bd;
            bar_eps_tno[tid][c] -= bd;
          }
        }
      }
      cot.bar_f_loc[tr.i * n_mo + tr.i] += bar_focc;
      cot.bar_f_loc[tr.j * n_mo + tr.j] += bar_focc;
      cot.bar_f_loc[tr.k * n_mo + tr.k] += bar_focc;
    }
  } else if (options.triples_model == SmoothTriplesModel::LocalT1) {
    // Forward (T1) residual: R_t(T3) = W_t - denom_t * T3_t - W_tno_semi(coup_t(T3)) = 0
    // Adjoint equation: (dR/dT3)^T * lam3 + bar_t3_direct = 0
    //   => -denom_t * lam3_t - (d coup / d T3)^T (W_tno_semi^T lam3) + bar_t3_direct = 0!
    //   Note: setting z3_t = lam3_t, then at stationarity bar_w_bar[t] += z3_t!
    std::size_t t3_packed_len = 0;
    std::vector<std::size_t> t3_offsets(n_triples, 0);
    std::vector<std::vector<double>> z3(n_triples);
    for (std::size_t tid = 0; tid < n_triples; ++tid) {
      const auto& tr = triples[tid];
      const std::size_t rt = tr.r_tno;
      t3_offsets[tid] = t3_packed_len;
      t3_packed_len += rt * rt * rt;
      z3[tid].assign(rt * rt * rt, 0.0);
      if (rt == 0) continue;
      const double f_occ = (*st.f_loc)[tr.i * n_mo + tr.i] + (*st.f_loc)[tr.j * n_mo + tr.j] +
                           (*st.f_loc)[tr.k * n_mo + tr.k];
      for (std::size_t a = 0; a < rt; ++a) {
        for (std::size_t b = 0; b < rt; ++b) {
          for (std::size_t c = 0; c < rt; ++c) {
            const std::size_t idx = (a * rt + b) * rt + c;
            const double denom = f_occ - tr.eps_tno[a] - tr.eps_tno[b] - tr.eps_tno[c];
            z3[tid][idx] = bar_t3_direct[tid][idx] / denom;
          }
        }
      }
    }

    auto get_tno_overlap = [&](std::size_t t1_id, std::size_t t2_id) {
      const std::size_t r1 = triples[t1_id].r_tno;
      const std::size_t r2 = triples[t2_id].r_tno;
      std::vector<double> s(r1 * r2, 0.0);
      if (t1_id == t2_id) {
        for (std::size_t a = 0; a < r1; ++a) s[a * r1 + a] = 1.0;
      } else if (r1 > 0 && r2 > 0) {
        tensor::cpu_gemm('T', 'N', r1, r2, n_vir, triples[t1_id].q_tno.data(),
                         triples[t2_id].q_tno.data(), s.data(), 1.0, 0.0, plan);
      }
      return s;
    };

    std::vector<std::vector<double>> diis_vecs, diis_errs;
    std::vector<double> empty_v;
    bool converged = (t3_packed_len == 0);
    for (std::size_t iter = 1; iter <= options.t1_adjoint_max_iterations && !converged; ++iter) {
      // Accumulate transpose coupling: bar_t3_coup[qid] = sum_{tid} -(d(W_tno coup_tid)/dT3_qid)^T
      // z3[tid].
      std::vector<std::vector<double>> bar_t3_coup(n_triples);
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        bar_t3_coup[tid].assign(triples[tid].r_tno * triples[tid].r_tno * triples[tid].r_tno, 0.0);
      }
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        const auto& tr = triples[tid];
        const std::size_t rt = tr.r_tno;
        if (rt == 0) continue;
        std::vector<double> bar_coup = z3[tid];
        if (tr.use_smooth_w_tno) {
          const std::size_t req_q = t_aot::smooth_triples_apply_q_arena_elements(rt);
          ensure_arena(t_arena, req_q);
          // W_tno_semi is symmetric so (W x W x W)^T = W x W x W!
          const auto q_out = t_aot::run_smooth_triples_apply_q_cpu(
              rt,
              t_aot::smooth_triples_apply_q_Inputs{.q = tr.w_tno_semi.data(), .x = z3[tid].data()},
              t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
          bar_coup.assign(q_out.y, q_out.y + rt * rt * rt);
        }
        auto rev_nbr = [&](std::size_t u0, std::size_t u1, std::size_t u2, double f_val) {
          if (std::abs(f_val) <= 1.0e-15) return;
          std::pair<std::size_t, int> ord[3] = {{u0, 0}, {u1, 1}, {u2, 2}};
          std::sort(ord, ord + 3, [](const auto& a, const auto& b) { return a.first < b.first; });
          auto it = st.triple_lookup->find({ord[0].first, ord[1].first, ord[2].first});
          if (it == st.triple_lookup->end()) return;
          const std::size_t qid = it->second;
          const std::size_t rq = triples[qid].r_tno;
          if (rq == 0) return;
          int perm[3] = {0, 1, 2};
          for (int s = 0; s < 3; ++s) perm[ord[s].second] = s;
          const double f_eff = f_val * triples[qid].w_trip;
          if (std::abs(f_eff) <= 1.0e-15) return;
          const auto s_mat = get_tno_overlap(tid, qid);
          vjp_rect_3leg(s_mat, rt, rq, triples[qid].t3_block, perm, -f_eff, bar_coup,
                        &bar_t3_coup[qid], nullptr, plan, flops_acc);
        };
        for (std::size_t m = 0; m < n_occ; ++m) {
          if (m != tr.i) rev_nbr(m, tr.j, tr.k, (*st.f_loc)[m * n_mo + tr.i]);
          if (m != tr.j) rev_nbr(tr.i, m, tr.k, (*st.f_loc)[m * n_mo + tr.j]);
          if (m != tr.k) rev_nbr(tr.i, tr.j, m, (*st.f_loc)[m * n_mo + tr.k]);
        }
      }

      double rsq = 0.0;
      std::vector<double> z3_next(t3_packed_len, 0.0), dz3_packed(t3_packed_len, 0.0);
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        const auto& tr = triples[tid];
        const std::size_t rt = tr.r_tno;
        if (rt == 0) continue;
        const double f_occ = (*st.f_loc)[tr.i * n_mo + tr.i] + (*st.f_loc)[tr.j * n_mo + tr.j] +
                             (*st.f_loc)[tr.k * n_mo + tr.k];
        const std::size_t off = t3_offsets[tid];
        for (std::size_t a = 0; a < rt; ++a) {
          for (std::size_t b = 0; b < rt; ++b) {
            for (std::size_t c = 0; c < rt; ++c) {
              const std::size_t idx = (a * rt + b) * rt + c;
              const double denom = f_occ - tr.eps_tno[a] - tr.eps_tno[b] - tr.eps_tno[c];
              // Residual: bar_t3_direct - denom * z3 + bar_t3_coup = 0
              const double rval =
                  bar_t3_direct[tid][idx] - denom * z3[tid][idx] + bar_t3_coup[tid][idx];
              rsq += rval * rval;
              const double dz = rval / denom;
              dz3_packed[off + idx] = dz;
              z3_next[off + idx] = z3[tid][idx] + dz;
            }
          }
        }
      }
      t1_lam_iters_out = iter;
      const double rms = std::sqrt(rsq / static_cast<double>(t3_packed_len));
      if (rms < options.t1_adjoint_tolerance) {
        converged = true;
        break;
      }
      if (diis_vecs.size() == 6) {
        diis_vecs.erase(diis_vecs.begin());
        diis_errs.erase(diis_errs.begin());
      }
      diis_vecs.push_back(z3_next);
      diis_errs.push_back(std::move(dz3_packed));
      extrapolate_pulay_diis(diis_vecs, diis_errs, z3_next, empty_v, t3_packed_len, 0);
      for (std::size_t tid = 0; tid < n_triples; ++tid) {
        const std::size_t rt = triples[tid].r_tno;
        if (rt > 0) std::copy_n(z3_next.data() + t3_offsets[tid], rt * rt * rt, z3[tid].data());
      }
    }
    if (!converged) {
      throw std::runtime_error("SparseDlpno iterative (T1) adjoint failed to converge");
    }

    // Pull back <z3, dR_t1 / d(W, f_loc, eps_tno, w_tno_semi, Q_tno, w_trip)>!
    for (std::size_t tid = 0; tid < n_triples; ++tid) {
      const auto& tr = triples[tid];
      const std::size_t rt = tr.r_tno;
      if (rt == 0) continue;
      const std::size_t rt3 = rt * rt * rt;
      double bar_focc = 0.0;
      for (std::size_t a = 0; a < rt; ++a) {
        for (std::size_t b = 0; b < rt; ++b) {
          for (std::size_t c = 0; c < rt; ++c) {
            const std::size_t idx = (a * rt + b) * rt + c;
            const double zv = z3[tid][idx];
            bar_w_bar[tid][idx] += zv;
            const double bd = -zv * tr.t3_block[idx];
            bar_focc += bd;
            bar_eps_tno[tid][a] -= bd;
            bar_eps_tno[tid][b] -= bd;
            bar_eps_tno[tid][c] -= bd;
          }
        }
      }
      cot.bar_f_loc[tr.i * n_mo + tr.i] += bar_focc;
      cot.bar_f_loc[tr.j * n_mo + tr.j] += bar_focc;
      cot.bar_f_loc[tr.k * n_mo + tr.k] += bar_focc;

      // Rebuild raw coup[tid] to differentiate -W_tno_semi(coup) via smooth_triples_apply_q_vjp!
      std::vector<double> coup(rt3, 0.0);
      auto fwd_nbr = [&](std::size_t u0, std::size_t u1, std::size_t u2, double f_val) {
        if (std::abs(f_val) <= 1.0e-15) return;
        std::pair<std::size_t, int> ord[3] = {{u0, 0}, {u1, 1}, {u2, 2}};
        std::sort(ord, ord + 3, [](const auto& a, const auto& b) { return a.first < b.first; });
        auto it = st.triple_lookup->find({ord[0].first, ord[1].first, ord[2].first});
        if (it == st.triple_lookup->end()) return;
        const std::size_t qid = it->second;
        if (triples[qid].r_tno == 0) return;
        int perm[3] = {0, 1, 2};
        for (int s = 0; s < 3; ++s) perm[ord[s].second] = s;
        const double f_eff = f_val * triples[qid].w_trip;
        if (std::abs(f_eff) <= 1.0e-15) return;
        const auto s_mat = get_tno_overlap(tid, qid);
        forward_rect_3leg(s_mat, rt, triples[qid].r_tno, triples[qid].t3_block, perm, f_eff, coup,
                          plan, flops_acc);
      };
      for (std::size_t m = 0; m < n_occ; ++m) {
        if (m != tr.i) fwd_nbr(m, tr.j, tr.k, (*st.f_loc)[m * n_mo + tr.i]);
        if (m != tr.j) fwd_nbr(tr.i, m, tr.k, (*st.f_loc)[m * n_mo + tr.j]);
        if (m != tr.k) fwd_nbr(tr.i, tr.j, m, (*st.f_loc)[m * n_mo + tr.k]);
      }

      std::vector<double> bar_coup(rt3, 0.0);
      for (std::size_t u = 0; u < rt3; ++u) bar_coup[u] = -z3[tid][u];
      if (tr.use_smooth_w_tno) {
        const std::size_t req_qv = t_aot::smooth_triples_apply_q_vjp_arena_elements(rt);
        ensure_arena(t_arena, req_qv);
        const auto qv = t_aot::run_smooth_triples_apply_q_vjp_cpu(
            rt,
            t_aot::smooth_triples_apply_q_vjp_Inputs{
                .bar_y = bar_coup.data(), .q = tr.w_tno_semi.data(), .x = coup.data()},
            t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        flops_acc += t_aot::smooth_triples_apply_q_vjp_contraction_work(rt);
        for (std::size_t u = 0; u < rt * rt; ++u) bar_w_tno_semi[tid][u] += qv.bar_q[u];
        bar_coup.assign(qv.bar_x, qv.bar_x + rt3);
      }

      auto rev_nbr_full = [&](std::size_t u0, std::size_t u1, std::size_t u2, std::size_t f_row,
                              std::size_t f_col) {
        const double f_val = (*st.f_loc)[f_row * n_mo + f_col];
        std::pair<std::size_t, int> ord[3] = {{u0, 0}, {u1, 1}, {u2, 2}};
        std::sort(ord, ord + 3, [](const auto& a, const auto& b) { return a.first < b.first; });
        auto it = st.triple_lookup->find({ord[0].first, ord[1].first, ord[2].first});
        if (it == st.triple_lookup->end()) return;
        const std::size_t qid = it->second;
        const std::size_t rq = triples[qid].r_tno;
        if (rq == 0) return;
        int perm[3] = {0, 1, 2};
        for (int s = 0; s < 3; ++s) perm[ord[s].second] = s;
        const double f_eff = f_val * triples[qid].w_trip;
        const auto s_mat = get_tno_overlap(tid, qid);
        std::vector<double> bar_s(rt * rq, 0.0);
        const double bar_feff = vjp_rect_3leg(s_mat, rt, rq, triples[qid].t3_block, perm, f_eff,
                                              bar_coup, nullptr, &bar_s, plan, flops_acc);
        cot.bar_f_loc[f_row * n_mo + f_col] += bar_feff * triples[qid].w_trip;
        bar_w_trip[qid] += bar_feff * f_val;
        if (tid != qid) {
          tensor::cpu_gemm('N', 'T', n_vir, rt, rq, triples[qid].q_tno.data(), bar_s.data(),
                           bar_q_tno[tid].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, rq, rt, triples[tid].q_tno.data(), bar_s.data(),
                           bar_q_tno[qid].data(), 1.0, 1.0, plan);
        }
      };
      for (std::size_t m = 0; m < n_occ; ++m) {
        if (m != tr.i) rev_nbr_full(m, tr.j, tr.k, m, tr.i);
        if (m != tr.j) rev_nbr_full(tr.i, m, tr.k, m, tr.j);
        if (m != tr.k) rev_nbr_full(tr.i, tr.j, m, m, tr.k);
      }
    }
  }

  // 3. Reverse build_triple_wv for every active triple!
  static constexpr int kSplits[3][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}};
  static constexpr int kPerms[6][4] = {
      {0, 1, 2, 0}, {1, 0, 2, 0}, {0, 2, 1, 1}, {2, 0, 1, 1}, {1, 2, 0, 2}, {2, 1, 0, 2},
  };

  // Precompute exact AO-pair overlap adjacency and sparse deferred accumulators for local-fit
  // triples so that:
  //   - eov_t_raw and eoo_sub reuse forward Stage 5's LocalThreeCenterProvider (zero nbf^2 AO
  //     gathers per triple!),
  //   - OV and OO 3-center pullbacks accumulate into O(N) sparse per-aux structures flushed in ONE
  //     aux-outer BLAS-3 sweep at the end of pullback_sparse_triples, and
  //   - VV forward & reverse share ONE sparse-overlap half-transform tmp_half across all 3 splits.
  static constexpr std::size_t kInvalidSlot = std::numeric_limits<std::size_t>::max();
  const bool have_local_3c = (st.local_3c_orb_half_ao != nullptr) &&
                             (st.local_3c_orb_aux_slot != nullptr) &&
                             (st.local_3c_orb_half_ao->size() == n_occ) &&
                             (st.local_3c_orb_aux_slot->size() == n_occ * naux);
  std::vector<std::vector<std::size_t>> ao_ovlp_nbrs(st.use_trip_lfit ? nbf : 0);
  std::vector<std::vector<double>> bar_h_occ(st.use_trip_lfit && have_local_3c ? n_occ : 0);
  std::vector<std::vector<unsigned char>> bar_h_occ_touched(
      st.use_trip_lfit && have_local_3c ? n_occ : 0);
  std::vector<std::unordered_map<std::size_t, double>> bar_eoo_by_aux(st.use_trip_lfit ? naux : 0);
  std::vector<double> l_occ_cols(st.use_trip_lfit ? (n_occ * nbf) : 0, 0.0);
  const std::size_t n_pairs = pairs.size();
  std::vector<std::vector<double>> bar_c_pno_ao_trip(st.use_trip_lfit ? n_pairs : 0);
  std::vector<unsigned char> bar_c_pno_ao_trip_touched(st.use_trip_lfit ? n_pairs : 0, 0);
  if (st.use_trip_lfit) {
    for (std::size_t o = 0; o < n_occ; ++o) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        l_occ_cols[o * nbf + nu] = (*st.l_occ)[nu * n_occ + o];
      }
    }
    if (st.local_cc_ctx != nullptr && st.local_cc_ctx->ao_ovlp_nbrs.size() == nbf) {
      ao_ovlp_nbrs = st.local_cc_ctx->ao_ovlp_nbrs;
    } else {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = mu; nu < nbf; ++nu) {
          const double* ptr = ref.df.three_center.data() + (mu * nbf + nu) * naux;
          double mmax = 0.0;
          for (std::size_t s = 0; s < naux; ++s) mmax = std::max(mmax, std::abs(ptr[s]));
          if (mmax > 1.0e-15) {
            ao_ovlp_nbrs[mu].push_back(nu);
            if (nu != mu) ao_ovlp_nbrs[nu].push_back(mu);
          }
        }
      }
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        std::sort(ao_ovlp_nbrs[mu].begin(), ao_ovlp_nbrs[mu].end());
      }
    }
    if (have_local_3c) {
      for (std::size_t o = 0; o < n_occ; ++o) {
        const std::size_t sz = (*st.local_3c_orb_half_ao)[o].size();
        bar_h_occ[o].assign(sz, 0.0);
        bar_h_occ_touched[o].assign(nbf > 0 ? (sz / nbf) : 0, 0);
      }
    }
  }

  for (std::size_t tid = 0; tid < n_triples; ++tid) {
    const auto& tr = triples[tid];
    const std::size_t rt = tr.r_tno;
    if (rt == 0) continue;
    const std::size_t rt2 = rt * rt;
    const std::size_t rt3 = rt2 * rt;
    const std::size_t occ3[3] = {tr.i, tr.j, tr.k};

    // Determine local fit factor (with reverse cache!) for this triple.
    const auto t_sub_lfit0 = Clock::now();
    std::size_t m_aux_t = naux;
    LocalFitFactor t_fit{};
    bool use_lfit_this_triple = false;
    if (st.use_trip_lfit) {
      std::vector<double> w_aux_t(naux, 0.0);
      std::size_t nz_aux = 0;
      bool all_unit = true;
      for (std::size_t p = 0; p < naux; ++p) {
        const std::size_t at = static_cast<std::size_t>((*st.aux_atoms)[p]);
        const double wi = (*st.w_fit_atom)[tr.i * n_atoms + at];
        const double wj = (*st.w_fit_atom)[tr.j * n_atoms + at];
        const double wk = (*st.w_fit_atom)[tr.k * n_atoms + at];
        const double w = 1.0 - (1.0 - wi) * (1.0 - wj) * (1.0 - wk);
        w_aux_t[p] = w;
        if (w > 0.0) {
          ++nz_aux;
          if (w < 1.0 - 1.0e-14) all_unit = false;
        } else {
          all_unit = false;
        }
      }
      if (nz_aux == 0) continue;
      if (!all_unit || !st.need_global_b_mo) {
        t_fit = build_local_fit_factor(ref.df.metric, naux, w_aux_t, options.fit_gamma, true,
                                       *st.retained_sub, plan,
                                       /*allow_global_df_shortcut=*/st.need_global_b_mo,
                                       /*record_reverse_cache=*/true);
        if (!t_fit.use_global_df) {
          use_lfit_this_triple = true;
          m_aux_t = t_fit.active_aux.size();
          if (m_aux_t == 0) continue;
        }
      }
    }
    if (timing_out) timing_out->rev_tri_lfit_sec += elapsed_sec(t_sub_lfit0, Clock::now());

    // Recompute primal intermediates (bov_t, bvv_ab_t, g_dbc_split, w_raw, v_raw) cleanly.
    const auto t_sub_ov0 = Clock::now();
    std::vector<double> bov_t[3], eov_t_raw[3], h_sub_ov[3];
    std::vector<double> bvv_qt, c_t_ao;
    std::vector<std::size_t> ao_t;
    bool triple_has_cached_3c = false;
    if (use_lfit_this_triple) {
      c_t_ao.assign(nbf * rt, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, rt, n_vir, st.c_vir->data(), tr.q_tno.data(), c_t_ao.data(),
                       1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        double rmax = 0.0;
        for (std::size_t a = 0; a < rt; ++a) rmax = std::max(rmax, std::abs(c_t_ao[mu * rt + a]));
        if (rmax > 1.0e-13) ao_t.push_back(mu);
      }
      const double* l_ptr = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
      triple_has_cached_3c = have_local_3c;
      if (triple_has_cached_3c) {
        for (int m = 0; m < 3 && triple_has_cached_3c; ++m) {
          const std::size_t* slot_row = st.local_3c_orb_aux_slot->data() + occ3[m] * naux;
          for (std::size_t q = 0; q < m_aux_t; ++q) {
            if (slot_row[t_fit.active_aux[q]] == kInvalidSlot) {
              triple_has_cached_3c = false;
              break;
            }
          }
        }
      }
      if (triple_has_cached_3c) {
        for (int m = 0; m < 3; ++m) {
          const std::size_t o = occ3[m];
          h_sub_ov[m].assign(m_aux_t * nbf, 0.0);
          const std::size_t* slot_row = st.local_3c_orb_aux_slot->data() + o * naux;
          const auto& h_orb = (*st.local_3c_orb_half_ao)[o];
          for (std::size_t q = 0; q < m_aux_t; ++q) {
            const std::size_t slot = slot_row[t_fit.active_aux[q]];
            std::copy_n(h_orb.data() + slot * nbf, nbf, h_sub_ov[m].data() + q * nbf);
          }
          eov_t_raw[m].assign(m_aux_t * rt, 0.0);
          tensor::cpu_gemm('N', 'N', m_aux_t, rt, nbf, h_sub_ov[m].data(), c_t_ao.data(),
                           eov_t_raw[m].data(), 1.0, 0.0, plan);
          bov_t[m].assign(m_aux_t * rt, 0.0);
          tensor::cpu_gemm('N', 'N', m_aux_t, rt, m_aux_t, l_ptr, eov_t_raw[m].data(),
                           bov_t[m].data(), 1.0, 0.0, plan);
          flops_acc += 2 * m_aux_t * rt * (nbf + m_aux_t);
        }
      } else {
        std::vector<double> ao_slice(nbf * nbf, 0.0), l_col(nbf, 0.0), h_mu(nbf, 0.0);
        for (int m = 0; m < 3; ++m) {
          eov_t_raw[m].assign(m_aux_t * rt, 0.0);
          for (std::size_t nu = 0; nu < nbf; ++nu) l_col[nu] = (*st.l_occ)[nu * n_occ + occ3[m]];
          for (std::size_t q = 0; q < m_aux_t; ++q) {
            const std::size_t s = t_fit.active_aux[q];
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              for (std::size_t nu = 0; nu < nbf; ++nu) {
                ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + s];
              }
            }
            tensor::cpu_gemv('N', nbf, nbf, ao_slice.data(), l_col.data(), h_mu.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemv('T', nbf, rt, c_t_ao.data(), h_mu.data(), eov_t_raw[m].data() + q * rt,
                             1.0, 0.0, plan);
          }
          bov_t[m].assign(m_aux_t * rt, 0.0);
          tensor::cpu_gemm('N', 'N', m_aux_t, rt, m_aux_t, l_ptr, eov_t_raw[m].data(),
                           bov_t[m].data(), 1.0, 0.0, plan);
        }
      }
    } else {
      for (int m = 0; m < 3; ++m) {
        bov_t[m].assign(naux * rt, 0.0);
        tensor::cpu_gemm('N', 'N', naux, rt, n_vir, b_ov_by_occ[occ3[m]].data(), tr.q_tno.data(),
                         bov_t[m].data(), 1.0, 0.0, plan);
      }
      bvv_qt.assign(naux * n_vir * rt, 0.0);
      tensor::cpu_gemm('N', 'N', naux * n_vir, rt, n_vir, b_vv.data(), tr.q_tno.data(),
                       bvv_qt.data(), 1.0, 0.0, plan);
    }
    if (timing_out) timing_out->rev_tri_ov_sec += elapsed_sec(t_sub_ov0, Clock::now());

    const auto t_sub_vv0 = Clock::now();
    std::vector<double> s_split[3], bvv_ab_t_split[3], e3_ab_t_split[3], g_dbc_split[3];
    std::vector<double> c_ab_u_split[3];
    std::vector<std::size_t> ao_u_trip;
    std::vector<unsigned char> is_ao_t(use_lfit_this_triple ? nbf : 0, 0);
    std::vector<double> tmp_half_trip;
    const std::size_t m_rt = m_aux_t * rt;
    std::size_t pid_split[3] = {kInvalidPair, kInvalidPair, kInvalidPair};
    for (int sp_idx = 0; sp_idx < 3; ++sp_idx) {
      const std::size_t o_a = occ3[kSplits[sp_idx][0]];
      const std::size_t o_b = occ3[kSplits[sp_idx][1]];
      pid_split[sp_idx] = (*st.pair_lookup)[o_a * n_occ + o_b];
    }
    if (use_lfit_this_triple) {
      // Exact active row set ao_u_trip = (union_{nu in ao_t} ao_ovlp_nbrs[nu]) U (union ao_pno_t).
      // Any mu outside ao_u_trip has BOTH tmp_half[mu]==0 (hence bar_c_ab[mu]==0) AND
      // C_ab[mu]==0 across all 3 splits (hence z_half[mu]==0), so forward and reverse VV are
      // mathematically exact with zero dropped gradient terms!
      std::vector<unsigned char> mark_u(nbf, 0);
      for (std::size_t nu : ao_t) {
        is_ao_t[nu] = 1;
        for (std::size_t mu : ao_ovlp_nbrs[nu]) mark_u[mu] = 1;
      }
      for (int sp_idx = 0; sp_idx < 3; ++sp_idx) {
        const std::size_t pid_ab = pid_split[sp_idx];
        if (pid_ab == kInvalidPair || pairs[pid_ab].r_pno == 0) continue;
        if (st.ao_pno_t != nullptr && pid_ab < st.ao_pno_t->size() &&
            !(*st.ao_pno_t)[pid_ab].empty()) {
          for (std::size_t mu : (*st.ao_pno_t)[pid_ab]) mark_u[mu] = 1;
        } else {
          std::fill(mark_u.begin(), mark_u.end(), 1);
          break;
        }
      }
      ao_u_trip.reserve(nbf);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        if (mark_u[mu]) ao_u_trip.push_back(mu);
      }
      const std::size_t m_u = ao_u_trip.size();
      if (m_u > 0 && !ao_t.empty()) {
        tmp_half_trip.assign(m_u * m_rt, 0.0);
        std::vector<std::size_t> active_nbrs;
        std::vector<double> g_mat, ct_mat;
        active_nbrs.reserve(nbf);
        for (std::size_t u = 0; u < m_u; ++u) {
          const std::size_t mu = ao_u_trip[u];
          active_nbrs.clear();
          for (std::size_t nu : ao_ovlp_nbrs[mu]) {
            if (is_ao_t[nu]) active_nbrs.push_back(nu);
          }
          const std::size_t deg = active_nbrs.size();
          if (deg == 0) continue;
          g_mat.resize(deg * m_aux_t);
          ct_mat.resize(deg * rt);
          const std::size_t row_off = mu * nbf;
          for (std::size_t d = 0; d < deg; ++d) {
            const std::size_t nu = active_nbrs[d];
            const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
            double* gd = g_mat.data() + d * m_aux_t;
            for (std::size_t q = 0; q < m_aux_t; ++q) gd[q] = src[t_fit.active_aux[q]];
            std::copy_n(c_t_ao.data() + nu * rt, rt, ct_mat.data() + d * rt);
          }
          tensor::cpu_gemm('T', 'N', m_aux_t, rt, deg, g_mat.data(), ct_mat.data(),
                           tmp_half_trip.data() + u * m_rt, 1.0, 0.0, plan);
          flops_acc += 2 * deg * m_aux_t * rt;
        }
      }
    }
    for (int sp_idx = 0; sp_idx < 3; ++sp_idx) {
      const int m_c = kSplits[sp_idx][2];
      const std::size_t pid_ab = pid_split[sp_idx];
      if (pid_ab == kInvalidPair || pairs[pid_ab].r_pno == 0) continue;
      const auto& sp_ab = pairs[pid_ab];
      const std::size_t rab = sp_ab.r_pno;
      s_split[sp_idx].assign(rt * rab, 0.0);
      tensor::cpu_gemm('T', 'N', rt, rab, n_vir, tr.q_tno.data(), sp_ab.q_pno.data(),
                       s_split[sp_idx].data(), 1.0, 0.0, plan);
      bvv_ab_t_split[sp_idx].assign(m_aux_t * rab * rt, 0.0);
      if (use_lfit_this_triple) {
        const std::size_t m_u = ao_u_trip.size();
        e3_ab_t_split[sp_idx].assign(m_aux_t * rab * rt, 0.0);
        if (m_u > 0) {
          c_ab_u_split[sp_idx].assign(m_u * rab, 0.0);
          if (st.c_pno_ao_t != nullptr && pid_ab < st.c_pno_ao_t->size() &&
              (*st.c_pno_ao_t)[pid_ab].size() == nbf * rab) {
            const auto& c_ab_full = (*st.c_pno_ao_t)[pid_ab];
            for (std::size_t u = 0; u < m_u; ++u) {
              std::copy_n(c_ab_full.data() + ao_u_trip[u] * rab, rab,
                          c_ab_u_split[sp_idx].data() + u * rab);
            }
          } else {
            std::vector<double> c_ab_full(nbf * rab, 0.0);
            tensor::cpu_gemm('N', 'N', nbf, rab, n_vir, st.c_vir->data(), sp_ab.q_pno.data(),
                             c_ab_full.data(), 1.0, 0.0, plan);
            for (std::size_t u = 0; u < m_u; ++u) {
              std::copy_n(c_ab_full.data() + ao_u_trip[u] * rab, rab,
                          c_ab_u_split[sp_idx].data() + u * rab);
            }
          }
          if (!tmp_half_trip.empty()) {
            std::vector<double> e3_rab_qt(rab * m_rt, 0.0);
            tensor::cpu_gemm('T', 'N', rab, m_rt, m_u, c_ab_u_split[sp_idx].data(),
                             tmp_half_trip.data(), e3_rab_qt.data(), 1.0, 0.0, plan);
            for (std::size_t a = 0; a < rab; ++a) {
              const double* src_a = e3_rab_qt.data() + a * m_rt;
              for (std::size_t q = 0; q < m_aux_t; ++q) {
                std::copy_n(src_a + q * rt, rt, e3_ab_t_split[sp_idx].data() + (q * rab + a) * rt);
              }
            }
            flops_acc += 2 * m_u * rab * m_rt;
          }
        }
        g_dbc_split[sp_idx].assign(rab * rt2, 0.0);
        const double* l_ptr = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
        std::vector<double> g_ov_mc(m_aux_t * rt, 0.0);
        tensor::cpu_gemm('T', 'N', m_aux_t, rt, m_aux_t, l_ptr, bov_t[m_c].data(), g_ov_mc.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', rab * rt, rt, m_aux_t, e3_ab_t_split[sp_idx].data(),
                         g_ov_mc.data(), g_dbc_split[sp_idx].data(), 1.0, 0.0, plan);
        flops_acc += 2 * m_aux_t * (m_aux_t * rt + rab * rt2);
      } else {
        for (std::size_t p = 0; p < naux; ++p) {
          tensor::cpu_gemm('T', 'N', rab, rt, n_vir, sp_ab.q_pno.data(),
                           bvv_qt.data() + p * n_vir * rt,
                           bvv_ab_t_split[sp_idx].data() + p * rab * rt, 1.0, 0.0, plan);
        }
        g_dbc_split[sp_idx].assign(rab * rt2, 0.0);
        tensor::cpu_gemm('T', 'N', rab * rt, rt, m_aux_t, bvv_ab_t_split[sp_idx].data(),
                         bov_t[m_c].data(), g_dbc_split[sp_idx].data(), 1.0, 0.0, plan);
      }
    }
    if (timing_out) timing_out->rev_tri_vv_sec += elapsed_sec(t_sub_vv0, Clock::now());

    // Per-triple cache for local-fit OO projections (eoo_sub, boo_lo1, deferred bar_boo_acc),
    // eliminating redundant recomputation across use_smooth_w_tno + 6 permutations and deferring
    // all OO 3-center pullbacks to the single end-of-stage aux-outer sweep!
    struct TripleOoCacheEntry {
      std::size_t l{0};
      std::size_t o1{0};
      std::vector<double> eoo_sub;
      std::vector<double> boo_lo1;
      std::vector<double> bar_boo;
      bool has_bar{false};
    };
    std::unordered_map<std::size_t, TripleOoCacheEntry> trip_oo_cache;
    auto get_trip_oo_entry = [&](std::size_t l, std::size_t o1) -> TripleOoCacheEntry& {
      const std::size_t key = l * n_occ + o1;
      auto it = trip_oo_cache.find(key);
      if (it != trip_oo_cache.end()) return it->second;
      auto& entry = trip_oo_cache[key];
      entry.l = l;
      entry.o1 = o1;
      entry.eoo_sub.assign(m_aux_t, 0.0);
      entry.boo_lo1.assign(m_aux_t, 0.0);
      const double* l_o1 = l_occ_cols.data() + o1 * nbf;
      bool cached_l = have_local_3c;
      if (cached_l) {
        const std::size_t* slot_row = st.local_3c_orb_aux_slot->data() + l * naux;
        const auto& h_orb = (*st.local_3c_orb_half_ao)[l];
        for (std::size_t q = 0; q < m_aux_t; ++q) {
          const std::size_t slot = slot_row[t_fit.active_aux[q]];
          if (slot == kInvalidSlot) {
            cached_l = false;
            break;
          }
          const double* hrow = h_orb.data() + slot * nbf;
          double acc = 0.0;
          for (std::size_t mu = 0; mu < nbf; ++mu) acc += hrow[mu] * l_o1[mu];
          entry.eoo_sub[q] = acc;
        }
      }
      if (!cached_l) {
        for (std::size_t q = 0; q < m_aux_t; ++q) {
          const std::size_t sa = t_fit.active_aux[q];
          double acc = 0.0;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const double lm = l_occ_cols[l * nbf + mu];
            for (std::size_t nu : ao_ovlp_nbrs[mu]) {
              acc += lm * ref.df.three_center[(mu * nbf + nu) * naux + sa] * l_o1[nu];
            }
          }
          entry.eoo_sub[q] = acc;
        }
      }
      const double* l_ptr = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
      tensor::cpu_gemv('N', m_aux_t, m_aux_t, l_ptr, entry.eoo_sub.data(), entry.boo_lo1.data(),
                       1.0, 0.0, plan);
      flops_acc += 2 * m_aux_t * (nbf + m_aux_t);
      return entry;
    };

    // Recompute raw w_raw, v_raw (needed only if tr.use_smooth_w_tno for apply_q_vjp!).
    std::vector<double> bar_w_raw = bar_w_bar[tid];
    std::vector<double> bar_v_raw = bar_v_bar[tid];
    if (tr.use_smooth_w_tno) {
      std::vector<double> w_raw(rt3, 0.0), v_raw(rt3, 0.0), wr(rt3, 0.0);
      for (int s = 0; s < 6; ++s) {
        const int p0 = kPerms[s][0], p1 = kPerms[s][1], p2 = kPerms[s][2], sp_idx = kPerms[s][3];
        const std::size_t o0 = occ3[p0], o1 = occ3[p1];
        std::fill(wr.begin(), wr.end(), 0.0);
        const std::size_t pid01 = pid_split[sp_idx];
        if (pid01 != kInvalidPair && pairs[pid01].r_pno > 0 && pair_cc_weight(pairs[pid01]) > 0.0) {
          const auto& sp01 = pairs[pid01];
          const std::size_t r01 = sp01.r_pno;
          std::vector<double> tc01, t_proj(rt * r01, 0.0);
          build_coupled_t2(sp01, tc01);
          tensor::cpu_gemm('N', (o0 <= o1) ? 'N' : 'T', rt, r01, r01, s_split[sp_idx].data(),
                           tc01.data(), t_proj.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', rt, rt2, r01, t_proj.data(), g_dbc_split[sp_idx].data(),
                           wr.data(), 1.0, 0.0, plan);
        }
        for (std::size_t l : (*st.cc_neighbors)[o0]) {
          const std::size_t pid0l = (*st.cc_pair_lookup)[o0 * n_occ + l];
          if (pid0l == kInvalidPair || pairs[pid0l].r_pno == 0 ||
              pair_cc_weight(pairs[pid0l]) <= 0.0)
            continue;
          const auto& sp0l = pairs[pid0l];
          const std::size_t r0l = sp0l.r_pno;
          std::vector<double> boo_lo1(m_aux_t, 0.0), v_c(rt, 0.0);
          const auto t_sub_oo0 = Clock::now();
          const double* boo_ptr = nullptr;
          if (use_lfit_this_triple) {
            boo_ptr = get_trip_oo_entry(l, o1).boo_lo1.data();
          } else {
            for (std::size_t p = 0; p < naux; ++p) boo_lo1[p] = b_oo[p * oo + l * n_occ + o1];
            boo_ptr = boo_lo1.data();
          }
          if (timing_out) timing_out->rev_tri_oo_sec += elapsed_sec(t_sub_oo0, Clock::now());
          tensor::cpu_gemv('T', m_aux_t, rt, bov_t[p2].data(), boo_ptr, v_c.data(), 1.0, 0.0, plan);
          std::vector<double> tc0l, s_t0l(rt * r0l, 0.0), tmp(rt * r0l, 0.0), t_ab(rt2, 0.0);
          build_coupled_t2(sp0l, tc0l);
          tensor::cpu_gemm('T', 'N', rt, r0l, n_vir, tr.q_tno.data(), sp0l.q_pno.data(),
                           s_t0l.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', (o0 <= l) ? 'N' : 'T', rt, r0l, r0l, s_t0l.data(), tc0l.data(),
                           tmp.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', rt, rt, r0l, tmp.data(), s_t0l.data(), t_ab.data(), 1.0, 0.0,
                           plan);
          for (std::size_t ab = 0; ab < rt2; ++ab) {
            for (std::size_t c = 0; c < rt; ++c) wr[ab * rt + c] -= t_ab[ab] * v_c[c];
          }
        }
        std::size_t dst_idx[3];
        for (std::size_t a = 0; a < rt; ++a) {
          dst_idx[p0] = a;
          for (std::size_t b = 0; b < rt; ++b) {
            dst_idx[p1] = b;
            for (std::size_t c = 0; c < rt; ++c) {
              dst_idx[p2] = c;
              w_raw[(dst_idx[0] * rt + dst_idx[1]) * rt + dst_idx[2]] += wr[(a * rt + b) * rt + c];
            }
          }
        }
      }
      v_raw = w_raw;
      std::vector<double> t1_t[3];
      for (int m = 0; m < 3; ++m) {
        t1_t[m].assign(rt, 0.0);
        tensor::cpu_gemv('T', n_vir, rt, tr.q_tno.data(), t1.data() + occ3[m] * n_vir,
                         t1_t[m].data(), 1.0, 0.0, plan);
      }
      std::vector<double> g_ij(rt2, 0.0), g_ik(rt2, 0.0), g_jk(rt2, 0.0);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[0].data(), bov_t[1].data(), g_ij.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[0].data(), bov_t[2].data(), g_ik.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[1].data(), bov_t[2].data(), g_jk.data(),
                       1.0, 0.0, plan);
      for (std::size_t a = 0; a < rt; ++a) {
        for (std::size_t b = 0; b < rt; ++b) {
          for (std::size_t c = 0; c < rt; ++c) {
            v_raw[(a * rt + b) * rt + c] += g_ij[a * rt + b] * t1_t[2][c] +
                                            g_ik[a * rt + c] * t1_t[1][b] +
                                            g_jk[b * rt + c] * t1_t[0][a];
          }
        }
      }

#if GENERATIVEQC_HAS_CUDA
      // Avoid 2-item per-triple GPU sync overhead on small TNO cubes (rt < 32); dispatch to CUDA
      // only when a single triple's 3-leg AOT VJP work amortizes PCIe + sync latency.
      if (options.use_cuda && rt >= 32) {
        std::vector<SparseCudaTriplesApplyQItem> aq_items;
        aq_items.reserve(2);
        bar_w_raw.assign(rt3, 0.0);
        bar_v_raw.assign(rt3, 0.0);
        aq_items.push_back(SparseCudaTriplesApplyQItem{
            .rt = rt,
            .q = tr.w_tno_semi.data(),
            .x = w_raw.data(),
            .bar_y = bar_w_bar[tid].data(),
            .y_out = nullptr,
            .bar_q_out = bar_w_tno_semi[tid].data(),
            .bar_x_out = bar_w_raw.data(),
        });
        aq_items.push_back(SparseCudaTriplesApplyQItem{
            .rt = rt,
            .q = tr.w_tno_semi.data(),
            .x = v_raw.data(),
            .bar_y = bar_v_bar[tid].data(),
            .y_out = nullptr,
            .bar_q_out = bar_w_tno_semi[tid].data(),
            .bar_x_out = bar_v_raw.data(),
        });
        flops_acc += run_sparse_dlpno_triples_apply_q_batch_cuda(
            aq_items, options.device_memory_budget_bytes, st.cuda_ctx, rev_cuda_tel);
      } else
#endif
      {
        const std::size_t req_qv = t_aot::smooth_triples_apply_q_vjp_arena_elements(rt);
        ensure_arena(t_arena, req_qv);
        const auto qvw = t_aot::run_smooth_triples_apply_q_vjp_cpu(
            rt,
            t_aot::smooth_triples_apply_q_vjp_Inputs{
                .bar_y = bar_w_bar[tid].data(), .q = tr.w_tno_semi.data(), .x = w_raw.data()},
            t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        for (std::size_t u = 0; u < rt2; ++u) bar_w_tno_semi[tid][u] += qvw.bar_q[u];
        bar_w_raw.assign(qvw.bar_x, qvw.bar_x + rt3);

        const auto qvv = t_aot::run_smooth_triples_apply_q_vjp_cpu(
            rt,
            t_aot::smooth_triples_apply_q_vjp_Inputs{
                .bar_y = bar_v_bar[tid].data(), .q = tr.w_tno_semi.data(), .x = v_raw.data()},
            t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        for (std::size_t u = 0; u < rt2; ++u) bar_w_tno_semi[tid][u] += qvv.bar_q[u];
        bar_v_raw.assign(qvv.bar_x, qvv.bar_x + rt3);
        flops_acc += 2 * t_aot::smooth_triples_apply_q_vjp_contraction_work(rt);
      }
    }

    // Reverse disconnected T1 term: v_raw = w_raw + g_ij t1_k + g_ik t1_j + g_jk t1_i.
    for (std::size_t u = 0; u < rt3; ++u) bar_w_raw[u] += bar_v_raw[u];

    std::vector<double> bar_bov_t[3];
    for (int m = 0; m < 3; ++m) bar_bov_t[m].assign(m_aux_t * rt, 0.0);
    {
      std::vector<double> t1_t[3], bar_t1_t[3];
      for (int m = 0; m < 3; ++m) {
        t1_t[m].assign(rt, 0.0);
        bar_t1_t[m].assign(rt, 0.0);
        tensor::cpu_gemv('T', n_vir, rt, tr.q_tno.data(), t1.data() + occ3[m] * n_vir,
                         t1_t[m].data(), 1.0, 0.0, plan);
      }
      std::vector<double> g_ij(rt2, 0.0), g_ik(rt2, 0.0), g_jk(rt2, 0.0);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[0].data(), bov_t[1].data(), g_ij.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[0].data(), bov_t[2].data(), g_ik.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', rt, rt, m_aux_t, bov_t[1].data(), bov_t[2].data(), g_jk.data(),
                       1.0, 0.0, plan);
      std::vector<double> bar_gij(rt2, 0.0), bar_gik(rt2, 0.0), bar_gjk(rt2, 0.0);
      for (std::size_t a = 0; a < rt; ++a) {
        for (std::size_t b = 0; b < rt; ++b) {
          for (std::size_t c = 0; c < rt; ++c) {
            const double bv = bar_v_raw[(a * rt + b) * rt + c];
            bar_gij[a * rt + b] += bv * t1_t[2][c];
            bar_t1_t[2][c] += bv * g_ij[a * rt + b];
            bar_gik[a * rt + c] += bv * t1_t[1][b];
            bar_t1_t[1][b] += bv * g_ik[a * rt + c];
            bar_gjk[b * rt + c] += bv * t1_t[0][a];
            bar_t1_t[0][a] += bv * g_jk[b * rt + c];
          }
        }
      }
      // Pull back g_ij = bov[0]^T bov[1], etc.
      tensor::cpu_gemm('N', 'T', m_aux_t, rt, rt, bov_t[1].data(), bar_gij.data(),
                       bar_bov_t[0].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', m_aux_t, rt, rt, bov_t[0].data(), bar_gij.data(),
                       bar_bov_t[1].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'T', m_aux_t, rt, rt, bov_t[2].data(), bar_gik.data(),
                       bar_bov_t[0].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', m_aux_t, rt, rt, bov_t[0].data(), bar_gik.data(),
                       bar_bov_t[2].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'T', m_aux_t, rt, rt, bov_t[2].data(), bar_gjk.data(),
                       bar_bov_t[1].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', m_aux_t, rt, rt, bov_t[1].data(), bar_gjk.data(),
                       bar_bov_t[2].data(), 1.0, 1.0, plan);
      for (int m = 0; m < 3; ++m) {
        // t1_t[m] = Q_t^T * t1[occ3[m]]
        tensor::cpu_gemv('N', n_vir, rt, tr.q_tno.data(), bar_t1_t[m].data(),
                         trip_adj.bar_t1.data() + occ3[m] * n_vir, 1.0, 1.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double t1v = t1[occ3[m] * n_vir + a];
          for (std::size_t col = 0; col < rt; ++col) {
            bar_q_tno[tid][a * rt + col] += t1v * bar_t1_t[m][col];
          }
        }
      }
    }

    // Reverse the 6 permutations of W_raw (Term 1 & Term 2)!
    std::vector<double> bar_s_split[3], bar_g_dbc_split[3];
    for (int sp_idx = 0; sp_idx < 3; ++sp_idx) {
      const std::size_t pid_ab = pid_split[sp_idx];
      if (pid_ab != kInvalidPair && pairs[pid_ab].r_pno > 0) {
        const std::size_t rab = pairs[pid_ab].r_pno;
        bar_s_split[sp_idx].assign(rt * rab, 0.0);
        bar_g_dbc_split[sp_idx].assign(rab * rt2, 0.0);
      }
    }
    std::vector<double> bar_l_fit_t(use_lfit_this_triple ? (m_aux_t * m_aux_t) : 0, 0.0);
    std::vector<double> bar_c_t_ao(use_lfit_this_triple ? (nbf * rt) : 0, 0.0);

    std::vector<double> bar_wr(rt3, 0.0);
    for (int s = 0; s < 6; ++s) {
      const int p0 = kPerms[s][0], p1 = kPerms[s][1], p2 = kPerms[s][2], sp_idx = kPerms[s][3];
      const std::size_t o0 = occ3[p0], o1 = occ3[p1];
      std::size_t src_idx[3];
      for (std::size_t a = 0; a < rt; ++a) {
        src_idx[p0] = a;
        for (std::size_t b = 0; b < rt; ++b) {
          src_idx[p1] = b;
          for (std::size_t c = 0; c < rt; ++c) {
            src_idx[p2] = c;
            bar_wr[(a * rt + b) * rt + c] =
                bar_w_raw[(src_idx[0] * rt + src_idx[1]) * rt + src_idx[2]];
          }
        }
      }

      // Reverse Term 1: wr += t_proj * g_dbc_split[sp_idx], t_proj = s_split * op(tc01).
      const std::size_t pid01 = pid_split[sp_idx];
      if (pid01 != kInvalidPair && pairs[pid01].r_pno > 0 && pair_cc_weight(pairs[pid01]) > 0.0) {
        const auto& sp01 = pairs[pid01];
        const std::size_t r01 = sp01.r_pno;
        std::vector<double> tc01, t_proj(rt * r01, 0.0);
        build_coupled_t2(sp01, tc01);
        const char tr_t = (o0 <= o1) ? 'N' : 'T';
        tensor::cpu_gemm('N', tr_t, rt, r01, r01, s_split[sp_idx].data(), tc01.data(),
                         t_proj.data(), 1.0, 0.0, plan);
        std::vector<double> bar_t_proj(rt * r01, 0.0);
        tensor::cpu_gemm('N', 'T', rt, r01, rt2, bar_wr.data(), g_dbc_split[sp_idx].data(),
                         bar_t_proj.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', r01, rt2, rt, t_proj.data(), bar_wr.data(),
                         bar_g_dbc_split[sp_idx].data(), 1.0, 1.0, plan);
        // t_proj = s_split * op(tc01)
        tensor::cpu_gemm('N', (o0 <= o1) ? 'T' : 'N', rt, r01, r01, bar_t_proj.data(), tc01.data(),
                         bar_s_split[sp_idx].data(), 1.0, 1.0, plan);
        std::vector<double> bar_tc(r01 * r01, 0.0);
        tensor::cpu_gemm('T', 'N', r01, r01, rt, s_split[sp_idx].data(), bar_t_proj.data(),
                         bar_tc.data(), 1.0, 0.0, plan);
        accum_bar_tc_trip(pid01, bar_tc.data(), /*transposed=*/(o0 > o1));
      }

      // Reverse Term 2: wr[a, b, c] -= t_ab[a, b] * v_c[c]
      for (std::size_t l : (*st.cc_neighbors)[o0]) {
        const std::size_t pid0l = (*st.cc_pair_lookup)[o0 * n_occ + l];
        if (pid0l == kInvalidPair || pairs[pid0l].r_pno == 0 || pair_cc_weight(pairs[pid0l]) <= 0.0)
          continue;
        const auto& sp0l = pairs[pid0l];
        const std::size_t r0l = sp0l.r_pno;
        std::vector<double> boo_lo1(use_lfit_this_triple ? 0 : naux, 0.0), v_c(rt, 0.0);
        const auto t_sub_oo1 = Clock::now();
        TripleOoCacheEntry* oo_entry_ptr = nullptr;
        const double* boo_ptr = nullptr;
        if (use_lfit_this_triple) {
          oo_entry_ptr = &get_trip_oo_entry(l, o1);
          boo_ptr = oo_entry_ptr->boo_lo1.data();
        } else {
          for (std::size_t p = 0; p < naux; ++p) boo_lo1[p] = b_oo[p * oo + l * n_occ + o1];
          boo_ptr = boo_lo1.data();
        }
        if (timing_out) timing_out->rev_tri_oo_sec += elapsed_sec(t_sub_oo1, Clock::now());
        tensor::cpu_gemv('T', m_aux_t, rt, bov_t[p2].data(), boo_ptr, v_c.data(), 1.0, 0.0, plan);
        std::vector<double> tc0l, s_t0l(rt * r0l, 0.0), tmp(rt * r0l, 0.0), t_ab(rt2, 0.0);
        build_coupled_t2(sp0l, tc0l);
        tensor::cpu_gemm('T', 'N', rt, r0l, n_vir, tr.q_tno.data(), sp0l.q_pno.data(), s_t0l.data(),
                         1.0, 0.0, plan);
        const char tr_t = (o0 <= l) ? 'N' : 'T';
        tensor::cpu_gemm('N', tr_t, rt, r0l, r0l, s_t0l.data(), tc0l.data(), tmp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'T', rt, rt, r0l, tmp.data(), s_t0l.data(), t_ab.data(), 1.0, 0.0,
                         plan);

        std::vector<double> bar_tab(rt2, 0.0), bar_vc(rt, 0.0);
        for (std::size_t ab = 0; ab < rt2; ++ab) {
          double bt = 0.0;
          const double tab = t_ab[ab];
          const double* bwr = bar_wr.data() + ab * rt;
          for (std::size_t c = 0; c < rt; ++c) {
            bt -= bwr[c] * v_c[c];
            bar_vc[c] -= bwr[c] * tab;
          }
          bar_tab[ab] = bt;
        }
        // Reverse v_c = bov_t[p2]^T * boo_lo1
        std::vector<double> bar_boo(m_aux_t, 0.0);
        tensor::cpu_gemv('N', m_aux_t, rt, bov_t[p2].data(), bar_vc.data(), bar_boo.data(), 1.0,
                         0.0, plan);
        for (std::size_t q = 0; q < m_aux_t; ++q) {
          for (std::size_t c = 0; c < rt; ++c) bar_bov_t[p2][q * rt + c] += boo_ptr[q] * bar_vc[c];
        }
        const auto t_sub_oo2 = Clock::now();
        if (use_lfit_this_triple) {
          if (!oo_entry_ptr->has_bar) {
            oo_entry_ptr->bar_boo.assign(m_aux_t, 0.0);
            oo_entry_ptr->has_bar = true;
          }
          for (std::size_t q = 0; q < m_aux_t; ++q) oo_entry_ptr->bar_boo[q] += bar_boo[q];
        } else {
          for (std::size_t p = 0; p < naux; ++p)
            cot.bar_b_oo[p * oo + l * n_occ + o1] += bar_boo[p];
        }
        if (timing_out) timing_out->rev_tri_oo_sec += elapsed_sec(t_sub_oo2, Clock::now());

        // Reverse t_ab = s_t0l * op(tc0l) * s_t0l^T
        std::vector<double> bar_tmp(rt * r0l, 0.0), bar_s(rt * r0l, 0.0), bar_tc(r0l * r0l, 0.0);
        tensor::cpu_gemm('N', 'N', rt, r0l, rt, bar_tab.data(), s_t0l.data(), bar_tmp.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('T', 'N', rt, r0l, rt, bar_tab.data(), tmp.data(), bar_s.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', (o0 <= l) ? 'T' : 'N', rt, r0l, r0l, bar_tmp.data(), tc0l.data(),
                         bar_s.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', r0l, r0l, rt, s_t0l.data(), bar_tmp.data(), bar_tc.data(), 1.0,
                         0.0, plan);
        accum_bar_tc_trip(pid0l, bar_tc.data(), /*transposed=*/(o0 > l));
        // s_t0l = Q_t^T * Q_0l
        tensor::cpu_gemm('N', 'T', n_vir, rt, r0l, sp0l.q_pno.data(), bar_s.data(),
                         bar_q_tno[tid].data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, r0l, rt, tr.q_tno.data(), bar_s.data(),
                         trip_adj.bar_q_pno[pid0l].data(), 1.0, 1.0, plan);
      }
    }

    // Flush deferred per-triple OO cotangents in ONE batched DGEMM into bar_l_fit_t and
    // bar_eoo_by_aux[s] (eliminating repeated pullback_local_3c_oo AO gathers/scatters!).
    if (use_lfit_this_triple && !trip_oo_cache.empty()) {
      const auto t_sub_oo3 = Clock::now();
      std::size_t n_oo_bar = 0;
      for (const auto& [k_oo, ent] : trip_oo_cache) {
        (void)k_oo;
        if (ent.has_bar) ++n_oo_bar;
      }
      if (n_oo_bar > 0) {
        std::vector<double> mat_bar_boo(m_aux_t * n_oo_bar, 0.0);
        std::vector<double> mat_eoo(m_aux_t * n_oo_bar, 0.0);
        std::vector<std::size_t> keys_oo;
        keys_oo.reserve(n_oo_bar);
        std::size_t col = 0;
        for (const auto& [k_oo, ent] : trip_oo_cache) {
          if (!ent.has_bar) continue;
          keys_oo.push_back(k_oo);
          for (std::size_t q = 0; q < m_aux_t; ++q) {
            mat_bar_boo[q * n_oo_bar + col] = ent.bar_boo[q];
            mat_eoo[q * n_oo_bar + col] = ent.eoo_sub[q];
          }
          ++col;
        }
        const double* l_ptr = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
        tensor::cpu_gemm('N', 'T', m_aux_t, m_aux_t, n_oo_bar, mat_bar_boo.data(), mat_eoo.data(),
                         bar_l_fit_t.data(), 1.0, 1.0, plan);
        std::vector<double> mat_bar_eoo(m_aux_t * n_oo_bar, 0.0);
        tensor::cpu_gemm('T', 'N', m_aux_t, n_oo_bar, m_aux_t, l_ptr, mat_bar_boo.data(),
                         mat_bar_eoo.data(), 1.0, 0.0, plan);
        flops_acc += 4 * m_aux_t * m_aux_t * n_oo_bar;
        for (std::size_t q = 0; q < m_aux_t; ++q) {
          auto& dst_map = bar_eoo_by_aux[t_fit.active_aux[q]];
          const double* row_be = mat_bar_eoo.data() + q * n_oo_bar;
          for (std::size_t c = 0; c < n_oo_bar; ++c) {
            if (row_be[c] != 0.0) dst_map[keys_oo[c]] += row_be[c];
          }
        }
      }
      if (timing_out) timing_out->rev_tri_oo_sec += elapsed_sec(t_sub_oo3, Clock::now());
    }

    // Reverse the 3 split caches: g_dbc_split, bvv_ab_t_split, s_split!
    std::vector<double> bar_bvv_qt(use_lfit_this_triple ? 0 : (naux * n_vir * rt), 0.0);
    std::vector<double> z_half_trip(use_lfit_this_triple ? (ao_u_trip.size() * m_rt) : 0, 0.0);
    bool z_half_touched = false;
    for (int sp_idx = 0; sp_idx < 3; ++sp_idx) {
      const std::size_t pid_ab = pid_split[sp_idx];
      const int m_c = kSplits[sp_idx][2];
      if (pid_ab == kInvalidPair || pairs[pid_ab].r_pno == 0) continue;
      const auto& sp_ab = pairs[pid_ab];
      const std::size_t rab = sp_ab.r_pno;

      // s_split = Q_t^T * Q_ab
      tensor::cpu_gemm('N', 'T', n_vir, rt, rab, sp_ab.q_pno.data(), bar_s_split[sp_idx].data(),
                       bar_q_tno[tid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', n_vir, rab, rt, tr.q_tno.data(), bar_s_split[sp_idx].data(),
                       trip_adj.bar_q_pno[pid_ab].data(), 1.0, 1.0, plan);

      const auto t_sub_vv1 = Clock::now();
      if (use_lfit_this_triple) {
        // g_dbc = e3_ab_t^T * g_ov_mc where g_ov_mc = L_t^T * bov_t[m_c] (avoids
        // O(m_aux_t^2*rab*rt)!).
        const double* l_ptr = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
        std::vector<double> g_ov_mc(m_aux_t * rt, 0.0);
        tensor::cpu_gemm('T', 'N', m_aux_t, rt, m_aux_t, l_ptr, bov_t[m_c].data(), g_ov_mc.data(),
                         1.0, 0.0, plan);
        std::vector<double> bar_e3_ab(m_aux_t * rab * rt, 0.0);
        tensor::cpu_gemm('N', 'T', m_aux_t, rab * rt, rt, g_ov_mc.data(),
                         bar_g_dbc_split[sp_idx].data(), bar_e3_ab.data(), 1.0, 0.0, plan);
        std::vector<double> bar_g_ov_mc(m_aux_t * rt, 0.0);
        tensor::cpu_gemm('N', 'N', m_aux_t, rt, rab * rt, e3_ab_t_split[sp_idx].data(),
                         bar_g_dbc_split[sp_idx].data(), bar_g_ov_mc.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', m_aux_t, m_aux_t, rt, bov_t[m_c].data(), bar_g_ov_mc.data(),
                         bar_l_fit_t.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', m_aux_t, rt, m_aux_t, l_ptr, bar_g_ov_mc.data(),
                         bar_bov_t[m_c].data(), 1.0, 1.0, plan);
        const std::size_t m_u = ao_u_trip.size();
        if (m_u > 0) {
          std::vector<double> bar_e3_rab_qt(rab * m_rt, 0.0);
          for (std::size_t a = 0; a < rab; ++a) {
            double* dst_a = bar_e3_rab_qt.data() + a * m_rt;
            for (std::size_t q = 0; q < m_aux_t; ++q) {
              std::copy_n(bar_e3_ab.data() + (q * rab + a) * rt, rt, dst_a + q * rt);
            }
          }
          if (!tmp_half_trip.empty()) {
            std::vector<double> bar_c_ab_u(m_u * rab, 0.0);
            tensor::cpu_gemm('N', 'T', m_u, rab, m_rt, tmp_half_trip.data(), bar_e3_rab_qt.data(),
                             bar_c_ab_u.data(), 1.0, 0.0, plan);
            auto& bcp = bar_c_pno_ao_trip[pid_ab];
            if (bcp.empty()) bcp.assign(nbf * rab, 0.0);
            bar_c_pno_ao_trip_touched[pid_ab] = 1;
            for (std::size_t u = 0; u < m_u; ++u) {
              double* dst = bcp.data() + ao_u_trip[u] * rab;
              const double* src = bar_c_ab_u.data() + u * rab;
              for (std::size_t a = 0; a < rab; ++a) dst[a] += src[a];
            }
            flops_acc += 2 * m_u * rab * m_rt;
          }
          tensor::cpu_gemm('N', 'N', m_u, m_rt, rab, c_ab_u_split[sp_idx].data(),
                           bar_e3_rab_qt.data(), z_half_trip.data(), 1.0, 1.0, plan);
          z_half_touched = true;
          flops_acc +=
              2 * (m_u * rab * m_rt + 3 * m_aux_t * m_aux_t * rt + 2 * m_aux_t * rab * rt2);
        }
      } else {
        // g_dbc = bvv_ab_t^T * bov_t[m_c]
        std::vector<double> bar_bvv_ab(m_aux_t * rab * rt, 0.0);
        tensor::cpu_gemm('N', 'T', m_aux_t, rab * rt, rt, bov_t[m_c].data(),
                         bar_g_dbc_split[sp_idx].data(), bar_bvv_ab.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', m_aux_t, rt, rab * rt, bvv_ab_t_split[sp_idx].data(),
                         bar_g_dbc_split[sp_idx].data(), bar_bov_t[m_c].data(), 1.0, 1.0, plan);
        for (std::size_t p = 0; p < naux; ++p) {
          const double* bb = bar_bvv_ab.data() + p * rab * rt;
          tensor::cpu_gemm('N', 'T', n_vir, rab, rt, bvv_qt.data() + p * n_vir * rt, bb,
                           trip_adj.bar_q_pno[pid_ab].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, rt, rab, sp_ab.q_pno.data(), bb,
                           bar_bvv_qt.data() + p * n_vir * rt, 1.0, 1.0, plan);
        }
      }
      if (timing_out) timing_out->rev_tri_vv_sec += elapsed_sec(t_sub_vv1, Clock::now());
    }
    if (use_lfit_this_triple && z_half_touched) {
      const auto t_sub_vv2 = Clock::now();
      const std::size_t m_u = ao_u_trip.size();
      std::vector<std::size_t> nz_ct_nbrs;
      nz_ct_nbrs.reserve(nbf);
      std::vector<double> g_mat, ct_mat, bar_ct_sub, bar_3c_sub;
      for (std::size_t u = 0; u < m_u; ++u) {
        const std::size_t mu = ao_u_trip[u];
        const auto& nbrs = ao_ovlp_nbrs[mu];
        const std::size_t deg = nbrs.size();
        if (deg == 0) continue;
        const double* z_u = z_half_trip.data() + u * m_rt;
        double zmax = 0.0;
        for (std::size_t k = 0; k < m_rt; ++k) zmax = std::max(zmax, std::abs(z_u[k]));
        if (zmax <= 1.0e-18) continue;
        g_mat.resize(deg * m_aux_t);
        const std::size_t row_off = mu * nbf;
        nz_ct_nbrs.clear();
        for (std::size_t d = 0; d < deg; ++d) {
          const std::size_t nu = nbrs[d];
          const double* src = ref.df.three_center.data() + (row_off + nu) * naux;
          double* gd = g_mat.data() + d * m_aux_t;
          for (std::size_t q = 0; q < m_aux_t; ++q) gd[q] = src[t_fit.active_aux[q]];
          if (is_ao_t[nu]) nz_ct_nbrs.push_back(nu);
        }
        bar_ct_sub.assign(deg * rt, 0.0);
        tensor::cpu_gemm('N', 'N', deg, rt, m_aux_t, g_mat.data(), z_u, bar_ct_sub.data(), 1.0, 0.0,
                         plan);
        for (std::size_t d = 0; d < deg; ++d) {
          double* dst_ct = bar_c_t_ao.data() + nbrs[d] * rt;
          const double* src_ct = bar_ct_sub.data() + d * rt;
          for (std::size_t b = 0; b < rt; ++b) dst_ct[b] += src_ct[b];
        }
        flops_acc += 2 * deg * m_aux_t * rt;
        const std::size_t deg_ct = nz_ct_nbrs.size();
        if (deg_ct > 0) {
          ct_mat.resize(deg_ct * rt);
          for (std::size_t d = 0; d < deg_ct; ++d) {
            std::copy_n(c_t_ao.data() + nz_ct_nbrs[d] * rt, rt, ct_mat.data() + d * rt);
          }
          bar_3c_sub.assign(deg_ct * m_aux_t, 0.0);
          tensor::cpu_gemm('N', 'T', deg_ct, m_aux_t, rt, ct_mat.data(), z_u, bar_3c_sub.data(),
                           1.0, 0.0, plan);
          for (std::size_t d = 0; d < deg_ct; ++d) {
            double* dst_3c = cot.bar_3c_ao_extra.data() + (row_off + nz_ct_nbrs[d]) * naux;
            const double* src_3c = bar_3c_sub.data() + d * m_aux_t;
            for (std::size_t q = 0; q < m_aux_t; ++q) dst_3c[t_fit.active_aux[q]] += src_3c[q];
          }
          flops_acc += 2 * deg_ct * m_aux_t * rt;
        }
      }
      if (timing_out) timing_out->rev_tri_vv_sec += elapsed_sec(t_sub_vv2, Clock::now());
    }

    // Reverse bov_t[0..2] and bvv_qt (or c_t_ao + t_fit)!
    if (use_lfit_this_triple) {
      const auto t_sub_ov1 = Clock::now();
      const double* l_ptr = t_fit.use_ref_w_metric ? ref.w_metric.data() : t_fit.l_fit.data();
      std::vector<double> v_mu_ov(triple_has_cached_3c ? (m_aux_t * nbf) : 0, 0.0);
      for (int m = 0; m < 3; ++m) {
        tensor::cpu_gemm('N', 'T', m_aux_t, m_aux_t, rt, bar_bov_t[m].data(), eov_t_raw[m].data(),
                         bar_l_fit_t.data(), 1.0, 1.0, plan);
        std::vector<double> bar_eov(m_aux_t * rt, 0.0);
        tensor::cpu_gemm('T', 'N', m_aux_t, rt, m_aux_t, l_ptr, bar_bov_t[m].data(), bar_eov.data(),
                         1.0, 0.0, plan);
        if (triple_has_cached_3c) {
          // Exact OV pullback using cached h_sub_ov[m] + deferred bar_h_occ[occ3[m]]:
          //   bar_c_t_ao += h_sub_ov[m]^T * bar_eov
          //   v_mu_ov[q, mu] = sum_c bar_eov[q, c] * c_t_ao[mu, c] -> bar_h_occ[o, slot(o, s_q)]!
          tensor::cpu_gemm('T', 'N', nbf, rt, m_aux_t, h_sub_ov[m].data(), bar_eov.data(),
                           bar_c_t_ao.data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'T', m_aux_t, nbf, rt, bar_eov.data(), c_t_ao.data(),
                           v_mu_ov.data(), 1.0, 0.0, plan);
          const std::size_t o = occ3[m];
          const std::size_t* slot_row = st.local_3c_orb_aux_slot->data() + o * naux;
          auto& bh_orb = bar_h_occ[o];
          auto& bt_orb = bar_h_occ_touched[o];
          for (std::size_t q = 0; q < m_aux_t; ++q) {
            const std::size_t slot = slot_row[t_fit.active_aux[q]];
            double* dst = bh_orb.data() + slot * nbf;
            const double* src = v_mu_ov.data() + q * nbf;
            for (std::size_t mu = 0; mu < nbf; ++mu) dst[mu] += src[mu];
            bt_orb[slot] = 1;
          }
          flops_acc += 4 * m_aux_t * nbf * rt + 4 * m_aux_t * m_aux_t * rt;
        } else {
          pullback_local_3c_ov(ref, *st.l_occ, n_occ, c_t_ao, t_fit.active_aux, occ3[m], rt,
                               bar_eov, cot.bar_l_occ, bar_c_t_ao, cot.bar_3c_ao_extra, plan,
                               flops_acc);
        }
      }
      tensor::cpu_gemm('N', 'T', nbf, n_vir, rt, bar_c_t_ao.data(), tr.q_tno.data(),
                       cot.bar_c_vir.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, rt, nbf, st.c_vir->data(), bar_c_t_ao.data(),
                       bar_q_tno[tid].data(), 1.0, 1.0, plan);
      if (timing_out) timing_out->rev_tri_ov_sec += elapsed_sec(t_sub_ov1, Clock::now());
      const auto t_sub_lfit1 = Clock::now();
      std::vector<double> bar_w_act;
      pullback_local_fit_factor(t_fit, naux, bar_l_fit_t, cot.bar_j_ao_extra,
                                cot.bar_w_metric_extra, cot.bar_p_proj_extra, cot.bar_j_kept_extra,
                                bar_w_act, plan, flops_acc);
      for (std::size_t a = 0; a < m_aux_t; ++a) {
        const std::size_t p = t_fit.active_aux[a];
        const std::size_t at = static_cast<std::size_t>((*st.aux_atoms)[p]);
        const double wi = (*st.w_fit_atom)[tr.i * n_atoms + at];
        const double wj = (*st.w_fit_atom)[tr.j * n_atoms + at];
        const double wk = (*st.w_fit_atom)[tr.k * n_atoms + at];
        const double bw = bar_w_act[a];
        cot.bar_w_fit_atom[tr.i * n_atoms + at] += bw * (1.0 - wj) * (1.0 - wk);
        cot.bar_w_fit_atom[tr.j * n_atoms + at] += bw * (1.0 - wi) * (1.0 - wk);
        cot.bar_w_fit_atom[tr.k * n_atoms + at] += bw * (1.0 - wi) * (1.0 - wj);
      }
      if (timing_out) timing_out->rev_tri_lfit_sec += elapsed_sec(t_sub_lfit1, Clock::now());
    } else {
      for (int m = 0; m < 3; ++m) {
        tensor::cpu_gemm('T', 'N', n_vir, rt, naux, b_ov_by_occ[occ3[m]].data(),
                         bar_bov_t[m].data(), bar_q_tno[tid].data(), 1.0, 1.0, plan);
        std::vector<double> bar_bo(naux * n_vir, 0.0);
        tensor::cpu_gemm('N', 'T', naux, n_vir, rt, bar_bov_t[m].data(), tr.q_tno.data(),
                         bar_bo.data(), 1.0, 0.0, plan);
        for (std::size_t p = 0; p < naux; ++p) {
          double* dst = cot.bar_b_ov.data() + (p * n_occ + occ3[m]) * n_vir;
          for (std::size_t a = 0; a < n_vir; ++a) dst[a] += bar_bo[p * n_vir + a];
        }
      }
      // bvv_qt = b_vv * Q_t
      tensor::cpu_gemm('T', 'N', n_vir, rt, naux * n_vir, b_vv.data(), bar_bvv_qt.data(),
                       bar_q_tno[tid].data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'T', naux * n_vir, n_vir, rt, bar_bvv_qt.data(), tr.q_tno.data(),
                       cot.bar_b_vv.data(), 1.0, 1.0, plan);
    }

    // 4. Reverse TNO construction (semicanonicalization + Gram eigensolve + X_t stacking)!
    const auto t_sub_tno0 = Clock::now();
    if (tr.canonical_tno) {
      for (std::size_t a = 0; a < n_vir; ++a) cot.bar_eps_vir[a] += bar_eps_tno[tid][a];
    } else {
      std::vector<double> bar_vf(rt * rt, 0.0), bar_w_kept(rt, 0.0);
      if (tr.use_smooth_w_tno) {
        // W_tno_semi = V_f^T diag(w_kept) V_f
        std::vector<double> bw_sym(rt * rt, 0.0);
        for (std::size_t a = 0; a < rt; ++a) {
          for (std::size_t b = 0; b < rt; ++b) {
            bw_sym[a * rt + b] =
                0.5 * (bar_w_tno_semi[tid][a * rt + b] + bar_w_tno_semi[tid][b * rt + a]);
          }
        }
        std::vector<double> v_bw(rt * rt, 0.0);
        tensor::cpu_gemm('N', 'N', rt, rt, rt, tr.f_eig.vectors.data(), bw_sym.data(), v_bw.data(),
                         1.0, 0.0, plan);
        for (std::size_t m = 0; m < rt; ++m) {
          double acc = 0.0;
          for (std::size_t a = 0; a < rt; ++a) {
            acc += tr.f_eig.vectors[m * rt + a] * v_bw[m * rt + a];
            bar_vf[m * rt + a] += 2.0 * tr.w_kept[m] * v_bw[m * rt + a];
          }
          bar_w_kept[m] += acc;
        }
      }
      // Q_tno = Q_raw * V_f
      std::vector<double> bar_q_raw(n_vir * rt, 0.0);
      tensor::cpu_gemm('N', 'T', n_vir, rt, rt, bar_q_tno[tid].data(), tr.f_eig.vectors.data(),
                       bar_q_raw.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', rt, rt, n_vir, tr.q_raw.data(), bar_q_tno[tid].data(),
                       bar_vf.data(), 1.0, 1.0, plan);
      const auto bar_f_tno = sym_eigen_vjp(tr.f_eig, bar_vf, bar_eps_tno[tid], rt, plan, flops_acc);
      if (tr.use_smooth_w_tno) {
        std::vector<double> q_raw_att(n_vir * rt, 0.0), q_bf(n_vir * rt, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t col = 0; col < rt; ++col) {
            q_raw_att[a * rt + col] = tr.w_kept[col] * tr.q_raw[a * rt + col];
          }
        }
        tensor::cpu_gemm('N', 'N', n_vir, rt, rt, q_raw_att.data(), bar_f_tno.data(), q_bf.data(),
                         1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double ea = (*st.eps_vir)[a];
          double be = 0.0;
          for (std::size_t col = 0; col < rt; ++col) {
            const double bqa = 2.0 * ea * q_bf[a * rt + col];
            bar_q_raw[a * rt + col] += tr.w_kept[col] * bqa;
            bar_w_kept[col] += tr.q_raw[a * rt + col] * bqa;
            be += q_raw_att[a * rt + col] * q_bf[a * rt + col];
          }
          cot.bar_eps_vir[a] += be;
        }
        for (std::size_t col = 0; col < rt; ++col) {
          bar_w_kept[col] +=
              -2.0 * kSmoothExitFockShift * tr.w_kept[col] * bar_f_tno[col * rt + col];
        }
      } else {
        std::vector<double> q_bf(n_vir * rt, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, rt, rt, tr.q_raw.data(), bar_f_tno.data(), q_bf.data(),
                         1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double ea = (*st.eps_vir)[a];
          double be = 0.0;
          for (std::size_t col = 0; col < rt; ++col) {
            bar_q_raw[a * rt + col] += 2.0 * ea * q_bf[a * rt + col];
            be += tr.q_raw[a * rt + col] * q_bf[a * rt + col];
          }
          cot.bar_eps_vir[a] += be;
        }
      }

      // Reverse Q_raw = X_t * Z_scaled, G_t = X_t^T X_t.
      const std::size_t r_sum = tr.r_sum;
      std::vector<double> z_scaled(r_sum * rt, 0.0);
      for (std::size_t col = 0; col < rt; ++col) {
        const std::size_t m = tr.kept_tno[col];
        const double inv_s = 1.0 / std::sqrt(tr.gram_eig.values[m]);
        for (std::size_t r = 0; r < r_sum; ++r) {
          z_scaled[r * rt + col] = tr.gram_eig.vectors[r * r_sum + m] * inv_s;
        }
      }
      std::vector<double> bar_x_t(n_vir * r_sum, 0.0), bar_z_scaled(r_sum * rt, 0.0);
      tensor::cpu_gemm('N', 'T', n_vir, r_sum, rt, bar_q_raw.data(), z_scaled.data(),
                       bar_x_t.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', r_sum, rt, n_vir, tr.x_t.data(), bar_q_raw.data(),
                       bar_z_scaled.data(), 1.0, 0.0, plan);
      std::vector<double> bar_z(r_sum * r_sum, 0.0), bar_sigma(r_sum, 0.0);
      for (std::size_t col = 0; col < rt; ++col) {
        const std::size_t m = tr.kept_tno[col];
        const double sig = tr.gram_eig.values[m];
        const double inv_s = 1.0 / std::sqrt(sig);
        const double inv_s3 = inv_s / sig;
        double dot_z = 0.0;
        for (std::size_t r = 0; r < r_sum; ++r) {
          bar_z[r * r_sum + m] += bar_z_scaled[r * rt + col] * inv_s;
          dot_z += tr.gram_eig.vectors[r * r_sum + m] * bar_z_scaled[r * rt + col];
        }
        bar_sigma[m] += -0.5 * inv_s3 * dot_z;
        if (options.mode == SmoothPnoMode::SmoothQuintic && bar_w_kept[col] != 0.0) {
          bar_sigma[m] +=
              bar_w_kept[col] * quintic_smoothstep_deriv(sig, options.tno_lo, options.tno_hi);
        }
      }
      const auto bar_gram = sym_eigen_vjp(tr.gram_eig, bar_z, bar_sigma, r_sum, plan, flops_acc);
      tensor::cpu_gemm('N', 'N', n_vir, r_sum, r_sum, tr.x_t.data(), bar_gram.data(),
                       bar_x_t.data(), 2.0, 1.0, plan);

      // Reverse X_t stacking into bar_q_pno, bar_pno_occ, bar_w_pno, bar_w_cc_pair!
      const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
      std::size_t col_off = 0;
      for (std::size_t pid : tr.pids) {
        if (pid == kInvalidPair) continue;
        const auto& sp = pairs[pid];
        const double w_cc = pair_cc_weight(sp);
        const double w_cc_sqrt = std::sqrt(std::max(0.0, w_cc));
        for (std::size_t col = 0; col < sp.r_pno; ++col) {
          const double occ_n = std::max(0.0, sp.pno_occ[col]);
          const double sqrt_occ = std::sqrt(occ_n);
          const double wp = (options.mode == SmoothPnoMode::SmoothQuintic) ? sp.w_pno[col] : 1.0;
          const double sn = inv_sqrt3 * w_cc_sqrt * wp * sqrt_occ;
          double bar_sn = 0.0;
          for (std::size_t a = 0; a < n_vir; ++a) {
            const double bxt = bar_x_t[a * r_sum + (col_off + col)];
            trip_adj.bar_q_pno[pid][a * sp.r_pno + col] += sn * bxt;
            bar_sn += sp.q_pno[a * sp.r_pno + col] * bxt;
          }
          if (options.mode == SmoothPnoMode::SmoothQuintic) {
            trip_adj.bar_w_pno[pid][col] += bar_sn * (inv_sqrt3 * w_cc_sqrt * sqrt_occ);
          }
          if (occ_n > 0.0 && sn > 0.0) {
            trip_adj.bar_pno_occ[pid][col] += bar_sn * (0.5 * sn / occ_n);
          }
          if (w_cc > 0.0 && sn > 0.0 && options.mode != SmoothPnoMode::FullCanonical) {
            trip_adj.bar_w_cc_pair[pid] += bar_sn * (0.5 * sn / w_cc);
          }
        }
        col_off += sp.r_pno;
      }
    }
    if (timing_out) timing_out->rev_tri_tno_sec += elapsed_sec(t_sub_tno0, Clock::now());

    // 5. Reverse triple screening weight w_trip = w_ijk * w_topo!
    if (bar_w_trip[tid] != 0.0) {
      if (options.enable_triple_screening) {
        const double bw_ijk = bar_w_trip[tid] * tr.w_topo;
        const double bs_ijk =
            bw_ijk * quintic_smoothstep_deriv(tr.s_ijk, options.triple_lo, options.triple_hi);
        if (bs_ijk != 0.0) {
          for (std::size_t at = 0; at < n_atoms; ++at) {
            const double di = (*st.d_atom)[tr.i * n_atoms + at];
            const double dj = (*st.d_atom)[tr.j * n_atoms + at];
            const double dk = (*st.d_atom)[tr.k * n_atoms + at];
            cot.bar_d_atom_extra[tr.i * n_atoms + at] += bs_ijk * dj * dk;
            cot.bar_d_atom_extra[tr.j * n_atoms + at] += bs_ijk * di * dk;
            cot.bar_d_atom_extra[tr.k * n_atoms + at] += bs_ijk * di * dj;
          }
        }
        if (options.mode != SmoothPnoMode::FullCanonical) {
          const double bw_topo = bar_w_trip[tid] * tr.w_ijk;
          const std::size_t p_ij = (*st.cc_pair_lookup)[tr.i * n_occ + tr.j];
          const std::size_t p_ik = (*st.cc_pair_lookup)[tr.i * n_occ + tr.k];
          const std::size_t p_jk = (*st.cc_pair_lookup)[tr.j * n_occ + tr.k];
          const double wij =
              (p_ij != kInvalidPair && pairs[p_ij].r_pno > 0) ? pair_cc_weight(pairs[p_ij]) : 0.0;
          const double wik =
              (p_ik != kInvalidPair && pairs[p_ik].r_pno > 0) ? pair_cc_weight(pairs[p_ik]) : 0.0;
          const double wjk =
              (p_jk != kInvalidPair && pairs[p_jk].r_pno > 0) ? pair_cc_weight(pairs[p_jk]) : 0.0;
          const double s_i = wij * wik, s_j = wij * wjk, s_k = wik * wjk;
          const double bs_i = bw_topo * (1.0 - s_j) * (1.0 - s_k);
          const double bs_j = bw_topo * (1.0 - s_i) * (1.0 - s_k);
          const double bs_k = bw_topo * (1.0 - s_i) * (1.0 - s_j);
          if (p_ij != kInvalidPair && pairs[p_ij].r_pno > 0) {
            trip_adj.bar_w_cc_pair[p_ij] += bs_i * wik + bs_j * wjk;
          }
          if (p_ik != kInvalidPair && pairs[p_ik].r_pno > 0) {
            trip_adj.bar_w_cc_pair[p_ik] += bs_i * wij + bs_k * wjk;
          }
          if (p_jk != kInvalidPair && pairs[p_jk].r_pno > 0) {
            trip_adj.bar_w_cc_pair[p_jk] += bs_j * wij + bs_k * wik;
          }
        }
      }
    }
  }

  // 5b. Flush deferred per-pair bar_c_pno_ao_trip ONCE per pair into bar_c_vir & bar_q_pno!
  if (st.use_trip_lfit) {
    const auto t_sub_vvf = Clock::now();
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      if (!bar_c_pno_ao_trip_touched[pid]) continue;
      const auto& sp = pairs[pid];
      const std::size_t rab = sp.r_pno;
      if (rab == 0) continue;
      tensor::cpu_gemm('N', 'T', nbf, n_vir, rab, bar_c_pno_ao_trip[pid].data(), sp.q_pno.data(),
                       cot.bar_c_vir.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, rab, nbf, st.c_vir->data(), bar_c_pno_ao_trip[pid].data(),
                       trip_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
      flops_acc += 4 * nbf * n_vir * rab;
    }
    if (timing_out) timing_out->rev_tri_vv_sec += elapsed_sec(t_sub_vvf, Clock::now());
  }

  // 6. Single aux-outer BLAS-3 sweep flushing deferred OV (bar_h_occ) and OO (bar_eoo_by_aux)
  //    3-center pullbacks into cot.bar_l_occ and cot.bar_3c_ao_extra (touches each aux slice ONCE).
  if (st.use_trip_lfit) {
    const auto t_sweep0 = Clock::now();
    std::vector<double> ao_slice(nbf * nbf, 0.0);
    std::vector<double> bar_ao(nbf * nbf, 0.0);
    std::vector<std::size_t> ov_orbs;
    ov_orbs.reserve(n_occ);
    std::vector<std::size_t> o1_pos(n_occ, kInvalidSlot), o2_pos(n_occ, kInvalidSlot);
    std::vector<std::size_t> o1_list, o2_list;
    o1_list.reserve(n_occ);
    o2_list.reserve(n_occ);

    for (std::size_t sa = 0; sa < naux; ++sa) {
      ov_orbs.clear();
      if (have_local_3c) {
        for (std::size_t o = 0; o < n_occ; ++o) {
          const std::size_t slot = (*st.local_3c_orb_aux_slot)[o * naux + sa];
          if (slot != kInvalidSlot && bar_h_occ_touched[o][slot]) ov_orbs.push_back(o);
        }
      }
      const auto& oo_map = bar_eoo_by_aux[sa];
      if (ov_orbs.empty() && oo_map.empty()) continue;

      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + sa];
        }
      }
      std::fill(bar_ao.begin(), bar_ao.end(), 0.0);

      if (!ov_orbs.empty()) {
        const std::size_t k_ov = ov_orbs.size();
        std::vector<double> u_mat(nbf * k_ov, 0.0), l_mat(nbf * k_ov, 0.0), h_nu(nbf * k_ov, 0.0);
        for (std::size_t c = 0; c < k_ov; ++c) {
          const std::size_t o = ov_orbs[c];
          const std::size_t slot = (*st.local_3c_orb_aux_slot)[o * naux + sa];
          const double* bh = bar_h_occ[o].data() + slot * nbf;
          const double* lo = l_occ_cols.data() + o * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            u_mat[mu * k_ov + c] = bh[mu];
            l_mat[mu * k_ov + c] = lo[mu];
          }
        }
        tensor::cpu_gemm('N', 'N', nbf, k_ov, nbf, ao_slice.data(), u_mat.data(), h_nu.data(), 1.0,
                         0.0, plan);
        for (std::size_t c = 0; c < k_ov; ++c) {
          const std::size_t o = ov_orbs[c];
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            cot.bar_l_occ[nu * n_occ + o] += h_nu[nu * k_ov + c];
          }
        }
        tensor::cpu_gemm('N', 'T', nbf, nbf, k_ov, u_mat.data(), l_mat.data(), bar_ao.data(), 1.0,
                         1.0, plan);
        flops_acc += 4 * nbf * nbf * k_ov;
      }

      if (!oo_map.empty()) {
        o1_list.clear();
        o2_list.clear();
        for (const auto& [key, val] : oo_map) {
          if (val == 0.0) continue;
          const std::size_t o1 = key / n_occ;
          const std::size_t o2 = key % n_occ;
          if (o1_pos[o1] == kInvalidSlot) {
            o1_pos[o1] = o1_list.size();
            o1_list.push_back(o1);
          }
          if (o2_pos[o2] == kInvalidSlot) {
            o2_pos[o2] = o2_list.size();
            o2_list.push_back(o2);
          }
        }
        const std::size_t n1 = o1_list.size();
        const std::size_t n2 = o2_list.size();
        if (n1 > 0 && n2 > 0) {
          std::vector<double> m_oo(n1 * n2, 0.0);
          for (const auto& [key, val] : oo_map) {
            if (val == 0.0) continue;
            const std::size_t o1 = key / n_occ;
            const std::size_t o2 = key % n_occ;
            m_oo[o1_pos[o1] * n2 + o2_pos[o2]] += val;
          }
          std::vector<double> l1_mat(nbf * n1, 0.0), l2_mat(nbf * n2, 0.0);
          for (std::size_t r = 0; r < n1; ++r) {
            const double* lo = l_occ_cols.data() + o1_list[r] * nbf;
            for (std::size_t mu = 0; mu < nbf; ++mu) l1_mat[mu * n1 + r] = lo[mu];
          }
          for (std::size_t c = 0; c < n2; ++c) {
            const double* lo = l_occ_cols.data() + o2_list[c] * nbf;
            for (std::size_t mu = 0; mu < nbf; ++mu) l2_mat[mu * n2 + c] = lo[mu];
          }
          std::vector<double> w2(nbf * n1, 0.0), w1(nbf * n2, 0.0);
          tensor::cpu_gemm('N', 'T', nbf, n1, n2, l2_mat.data(), m_oo.data(), w2.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'N', nbf, n2, n1, l1_mat.data(), m_oo.data(), w1.data(), 1.0, 0.0,
                           plan);
          std::vector<double> h_o1(nbf * n1, 0.0), h_o2(nbf * n2, 0.0);
          tensor::cpu_gemm('N', 'N', nbf, n1, nbf, ao_slice.data(), w2.data(), h_o1.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', nbf, n2, nbf, ao_slice.data(), w1.data(), h_o2.data(), 1.0,
                           0.0, plan);
          for (std::size_t r = 0; r < n1; ++r) {
            const std::size_t o1 = o1_list[r];
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              cot.bar_l_occ[mu * n_occ + o1] += h_o1[mu * n1 + r];
            }
          }
          for (std::size_t c = 0; c < n2; ++c) {
            const std::size_t o2 = o2_list[c];
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              cot.bar_l_occ[mu * n_occ + o2] += h_o2[mu * n2 + c];
            }
          }
          tensor::cpu_gemm('N', 'T', nbf, nbf, n1, l1_mat.data(), w2.data(), bar_ao.data(), 1.0,
                           1.0, plan);
          flops_acc += 2 * (2 * nbf * n1 * n2 + nbf * nbf * (2 * n1 + n2));
        }
        for (std::size_t o1 : o1_list) o1_pos[o1] = kInvalidSlot;
        for (std::size_t o2 : o2_list) o2_pos[o2] = kInvalidSlot;
      }

      for (std::size_t mn = 0; mn < nbf * nbf; ++mn) {
        cot.bar_3c_ao_extra[mn * naux + sa] += bar_ao[mn];
      }
    }
    if (timing_out) timing_out->rev_tri_ao_sweep_sec += elapsed_sec(t_sweep0, Clock::now());
  }
}

}  // namespace

void compute_sparse_dlpno_forces_from_state(const SparseReverseState& st,
                                            const SparseDlpnoOptions& options,
                                            SparseDlpnoResult& result) {
  const auto t_rev_start = Clock::now();
  const auto& ref = *st.ref;
  const auto& plan = options.linalg_plan;
  ScopedSmoothPlan scoped_plan(plan);
  ScopedSparseCcLinalgPlan scoped_sparse_plan(plan);

  const std::size_t ncoord = st.n_atoms * 3;
  const std::size_t n_pairs = st.pairs->size();
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t naux = st.naux;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  std::size_t rev_flops = 0;
#if GENERATIVEQC_HAS_CUDA
  SparseCudaTelemetry rev_cuda_tel{};
  auto flush_rev_cuda_telemetry = [&]() {
    result.stats.cuda_reverse_batches += rev_cuda_tel.batches;
    result.stats.cuda_reverse_kernels += rev_cuda_tel.kernels;
    result.stats.cuda_reverse_flops += rev_cuda_tel.flops;
    result.stats.cuda_h2d_bytes += rev_cuda_tel.h2d_bytes;
    result.stats.cuda_d2h_bytes += rev_cuda_tel.d2h_bytes;
    result.stats.cuda_sync_count += rev_cuda_tel.sync_count;
    result.stats.cuda_peak_device_bytes =
        std::max(result.stats.cuda_peak_device_bytes, rev_cuda_tel.peak_device_bytes);
    result.timing.cuda_h2d_sec += rev_cuda_tel.h2d_sec;
    result.timing.cuda_kernel_sec += rev_cuda_tel.kernel_sec;
    result.timing.cuda_d2h_sec += rev_cuda_tel.d2h_sec;
    result.timing.cuda_sync_sec += rev_cuda_tel.sync_sec;
    if (rev_cuda_tel.batches > 0) {
      result.stats.used_cuda = true;
      result.stats.execution_backend = "cuda";
    }
  };
#endif
  std::size_t rev_peak_bytes = 0;
  auto estimate_cot_bytes = [&](bool inc_cc) {
    std::size_t elems = st.n_mo * st.n_mo + n_vir + st.nbf * n_occ + st.nbf * n_vir +
                        st.nbf * n_vir + n_occ * st.nbf + n_occ * st.n_atoms + n_pairs +
                        n_occ * st.n_atoms + naux * naux + st.nbf * st.nbf * naux;
    if (st.need_global_b_mo) {
      elems += naux * ov + naux * st.n_mo_full * st.n_mo_full;
      if (inc_cc) elems += naux * oo + naux * n_vir * n_vir;
    }
    return elems * sizeof(double);
  };
  auto check_rev_budget = [&](std::size_t concurrent_rev_bytes, const char* stage_label) {
    rev_peak_bytes = std::max(rev_peak_bytes, concurrent_rev_bytes);
    const std::size_t total_live = st.forward_live_bytes + concurrent_rev_bytes;
    if (options.host_memory_budget_bytes > 0 && total_live > options.host_memory_budget_bytes) {
      throw std::runtime_error(
          std::string("SparseDlpno host memory budget exceeded at ") + stage_label +
          ": forward_live=" + std::to_string(st.forward_live_bytes) + " + reverse=" +
          std::to_string(concurrent_rev_bytes) + " = " + std::to_string(total_live) +
          " bytes > budget=" + std::to_string(options.host_memory_budget_bytes) + " bytes");
    }
  };
  {
    std::size_t lmp2_adj_bytes = estimate_cot_bytes(false);
    std::size_t max_d_pao = 0;
    for (const auto& sp : *st.pairs) {
      lmp2_adj_bytes += (3 * sp.d_pao * sp.d_pao + 2 * n_vir * sp.d_pao) * sizeof(double);
      max_d_pao = std::max(max_d_pao, sp.d_pao);
    }
    // Account for maximum simultaneous per-pair pullback scratch (bar_v, bar_lam, plus
    // tmp/t0_hat/k_hat/bar_k_hat/bar_t0_hat/bar_w_mp2 and congruence t_mat/mu_mat when
    // enable_mp2_pno is active) while per-pair cotangent arrays remain live.
    const std::size_t mp2_pno_scratch_bytes =
        (options.enable_mp2_pno ? (8 * max_d_pao * max_d_pao + 2 * max_d_pao)
                                : (max_d_pao * max_d_pao + max_d_pao)) *
        sizeof(double);
    lmp2_adj_bytes += mp2_pno_scratch_bytes;
    check_rev_budget(lmp2_adj_bytes, "reverse LMP2/CPHF allocation");
  }

  // 1. Analytic DF-RHF nuclear forces.
  result.hf_forces = compute_df_rhf_forces(ref, plan);

  // 2. Standalone local MP2 baseline forces (exact pullback of result.mp2_corr_energy).
  // Scope cot_mp2 so its nbf*nbf*naux buffers are released immediately after MP2 gradient assembly.
  {
    const auto t_lmp2_rev = Clock::now();
    SparseOrbitalDomainCotangents cot_mp2;
    cot_mp2.init(st, /*include_ccsd=*/false);
    std::size_t lmp2_adj_iters = 0;
    pullback_lmp2_pno_pao_and_fit(st, options, {}, {}, {}, {}, {}, {}, /*mp2_total_weight=*/1.0,
                                  /*mp2_retained_weight=*/0.0, cot_mp2, lmp2_adj_iters, rev_flops);
    result.lmp2_adjoint_iterations = lmp2_adj_iters;
    result.timing.reverse_lmp2_sec += elapsed_sec(t_lmp2_rev, Clock::now());

    const auto t_cphf_mp2 = Clock::now();
    double cpl_res = 0.0;
    const auto grad_mp2 =
        assemble_sparse_nuclear_gradient(st, options, cot_mp2, cpl_res, rev_flops);
    result.timing.reverse_cphf_cpl_sec += elapsed_sec(t_cphf_mp2, Clock::now());
    result.stats.cpl_residual_norm = cpl_res;

    result.mp2_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) result.mp2_forces[c] = -grad_mp2[c];
  }

  if (!options.include_ccsd) {
    result.cc_increment_forces.assign(ncoord, 0.0);
    result.triples_forces.assign(ncoord, 0.0);
    result.corr_forces = result.mp2_forces;
    result.total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      result.total_forces[c] = result.hf_forces[c] + result.corr_forces[c];
    }
    result.stats.reverse_contraction_flops = rev_flops;
    result.stats.reverse_peak_bytes = rev_peak_bytes;
    result.timing.reverse_total_sec = elapsed_sec(t_rev_start, Clock::now());
    return;
  }

  // 3. Sparse CCSD forces via compiler-owned Lambda solver + integral/PNO/PAO/fit pullback!
  std::size_t cc_cache_est_bytes =
      (st.use_cc_lfit ? (3 * st.n_mo * st.n_mo + 2 * st.nbf * st.n_mo + 2 * st.nbf * st.nbf + oo)
                      : (naux * oo + naux * ov + st.n_mo * st.n_mo + oo)) *
      sizeof(double);
  std::size_t cc_stage_rev_bytes = estimate_cot_bytes(true) + 3 * ov * sizeof(double);
  for (const auto& sp : *st.pairs) {
    const std::size_t m_aux = sp.fit.active_aux.size();
    const std::size_t m_ring = st.use_cc_lfit ? m_aux : naux;
    cc_cache_est_bytes +=
        (m_aux * sp.r_pno * sp.r_pno + 4 * m_ring * sp.r_pno + sp.r_pno * sp.r_pno) *
        sizeof(double);
    cc_stage_rev_bytes +=
        (6 * sp.r_pno * sp.r_pno + 2 * n_vir * sp.r_pno + 4 * m_ring * sp.r_pno) * sizeof(double);
  }
  if (st.use_cc_lfit && st.two_hop_neighbors != nullptr && st.cc_neighbors != nullptr &&
      st.cc_pair_lookup != nullptr) {
    // Charge retained Step 4.4e `exch_w1_p_cache` and `exch_w2_p_cache` (`w1_list` / `w2_list`)
    // entries to `cc_cache_est_bytes` so both `check_rev_budget` and PNO overlap headroom include
    // them before rebuilding the converged local CC cache (#3621 §5).
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t j : (*st.two_hop_neighbors)[k]) {
        for (std::size_t i : (*st.cc_neighbors)[j]) {
          const std::size_t pid_ik = (*st.cc_pair_lookup)[i * n_occ + k];
          const std::size_t pid_ij = (*st.cc_pair_lookup)[i * n_occ + j];
          if (pid_ik == kInvalidPair || pid_ij == kInvalidPair) continue;
          const auto& sp_ik = (*st.pairs)[pid_ik];
          const auto& sp_ij = (*st.pairs)[pid_ij];
          const double w_ik =
              (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp_ik.w_cc_pair;
          if (sp_ik.r_pno == 0 || sp_ij.r_pno == 0 || w_ik <= 0.0) continue;
          if (st.local_cc_ctx != nullptr && k < st.local_cc_ctx->exch_i_pos.size() &&
              i < st.local_cc_ctx->exch_i_pos[k].size() &&
              st.local_cc_ctx->exch_i_pos[k][i] == std::numeric_limits<std::size_t>::max()) {
            continue;
          }
          cc_cache_est_bytes += 2 * sp_ik.r_pno * sp_ij.r_pno * sizeof(double);
        }
      }
    }
  }
  check_rev_budget(cc_cache_est_bytes + cc_stage_rev_bytes, "reverse CCSD Lambda allocation");
  const auto t_cc_rev = Clock::now();
  SparseCcsdForwardCache cc_cache;
  SparseLocalCcForwardCache local_cc_cache;
  if (st.use_cc_lfit) {
    if (options.host_memory_budget_bytes > 0) {
      const std::size_t rev_live = st.forward_live_bytes + cc_cache_est_bytes + cc_stage_rev_bytes;
      const std::size_t ov_rem = (options.host_memory_budget_bytes > rev_live)
                                     ? (options.host_memory_budget_bytes - rev_live)
                                     : 0;
      st.local_cc_ctx->set_pno_overlap_budget(true, ov_rem);
    } else {
      st.local_cc_ctx->set_pno_overlap_budget(false, 0);
    }
    std::vector<double> r1_tmp, f_oo_tmp;
    std::vector<std::vector<double>> r2_tmp;
    eval_sparse_local_cc_residual(
        ref, *st.local_cc_ctx, *st.local_3c_orb_half_ao, *st.local_3c_orb_aux_slot, *st.l_occ,
        *st.c_vir, *st.f_loc, *st.pairs, *st.cc_pair_lookup, *st.cc_neighbors,
        *st.two_hop_neighbors, *st.overlapping_pairs, st.use_ao_ring, *st.u_pno, *st.t1, options,
        r1_tmp, r2_tmp, f_oo_tmp, nullptr, rev_flops, &local_cc_cache
#if GENERATIVEQC_HAS_CUDA
        ,
        st.cuda_ctx, &rev_cuda_tel
#endif
    );
    st.local_cc_ctx->clear_pno_overlap_cache();
  } else {
    cc_cache = build_ccsd_forward_cache(st, options, rev_flops);
  }
  const auto& pairs = *st.pairs;
  auto pair_cc_weight = [&](const SparsePair& sp) noexcept -> double {
    return (options.mode == SmoothPnoMode::FullCanonical) ? 1.0 : sp.w_cc_pair;
  };

  auto init_pno_adj = [&]() {
    SparseCcsdAdjointOut adj;
    adj.bar_t1.assign(ov, 0.0);
    adj.bar_t2_pno.resize(n_pairs);
    adj.bar_q_pno.resize(n_pairs);
    adj.bar_w_pno.resize(n_pairs);
    adj.bar_pno_occ.resize(n_pairs);
    adj.bar_k_pno.resize(n_pairs);
    adj.bar_t0_pno.resize(n_pairs);
    adj.bar_w_cc_pair.assign(n_pairs, 0.0);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const std::size_t r = pairs[pid].r_pno;
      adj.bar_t2_pno[pid].assign(r * r, 0.0);
      adj.bar_q_pno[pid].assign(n_vir * r, 0.0);
      adj.bar_w_pno[pid].assign(r, 0.0);
      adj.bar_pno_occ[pid].assign(r, 0.0);
      adj.bar_k_pno[pid].assign(r * r, 0.0);
      adj.bar_t0_pno[pid].assign(r * r, 0.0);
    }
    return adj;
  };

  // Scope cot_cc and pno_adj_cc so their buffers are released before triples reverse allocates!
  {
    SparseOrbitalDomainCotangents cot_cc;
    cot_cc.init(st, /*include_ccsd=*/true);
    auto pno_adj_cc = init_pno_adj();

    // Direct derivatives of E_ccsd = e_t2 + e_t1t1 + (e_mp2_total - e_mp2_retained):
    std::vector<double> de_dt1(ov, 0.0);
    std::vector<std::vector<double>> de_dt2(n_pairs);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      const auto& sp = pairs[pid];
      const std::size_t r = sp.r_pno;
      de_dt2[pid].assign(r * r, 0.0);
      if (r == 0) continue;
      const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
      double acc = 0.0;
      for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t b = 0; b < r; ++b) {
          const double t_ab = sp.t2_pno[a * r + b];
          const double t_ba = sp.t2_pno[b * r + a];
          const double k_ab = sp.k_pno[a * r + b];
          const double k_ba = sp.k_pno[b * r + a];
          const double u_ab = 2.0 * t_ab - t_ba;
          acc += u_ab * k_ab;
          const double fac = mult * sp.w_pair;
          de_dt2[pid][a * r + b] = fac * (2.0 * k_ab - k_ba);
          pno_adj_cc.bar_k_pno[pid][a * r + b] += fac * u_ab;
        }
      }
      cot_cc.bar_w_pair[pid] += mult * acc;
    }
    // Direct derivatives of e_t1t1 = sum_p mult * w_cc * sum_P (2 v_ii v_jj - v_ij v_ji),
    // where v[P, i, j] = sum_a b_ov[P, i, a] * t1[j, a].
    if (st.use_cc_lfit) {
      (void)eval_sparse_local_cc_t1t1_energy(ref, *st.local_cc_ctx, *st.local_3c_orb_half_ao,
                                             *st.local_3c_orb_aux_slot, *st.c_vir, pairs, *st.t1,
                                             options, &de_dt1, &pno_adj_cc, &cot_cc, st.aux_atoms,
                                             st.w_fit_atom, rev_flops);
    } else {
      std::vector<double> v_ij(naux * oo, 0.0), bar_v_ij(naux * oo, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, st.b_ov->data() + p * ov, st.t1->data(),
                         v_ij.data() + p * oo, 1.0, 0.0, plan);
      }
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = pairs[pid];
        const double w_cc = pair_cc_weight(sp);
        if (w_cc <= 0.0) continue;
        const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
        const double fac = mult * w_cc;
        double acc = 0.0;
        for (std::size_t p = 0; p < naux; ++p) {
          const double* vp = v_ij.data() + p * oo;
          double* bvp = bar_v_ij.data() + p * oo;
          const double vii = vp[sp.i * n_occ + sp.i];
          const double vjj = vp[sp.j * n_occ + sp.j];
          const double vij = vp[sp.i * n_occ + sp.j];
          const double vji = vp[sp.j * n_occ + sp.i];
          acc += 2.0 * vii * vjj - vij * vji;
          bvp[sp.i * n_occ + sp.i] += fac * 2.0 * vjj;
          bvp[sp.j * n_occ + sp.j] += fac * 2.0 * vii;
          bvp[sp.i * n_occ + sp.j] -= fac * vji;
          bvp[sp.j * n_occ + sp.i] -= fac * vij;
        }
        if (options.mode != SmoothPnoMode::FullCanonical) {
          pno_adj_cc.bar_w_cc_pair[pid] += mult * acc;
        }
      }
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bvp = bar_v_ij.data() + p * oo;
        tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_occ, bvp, st.b_ov->data() + p * ov,
                         de_dt1.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, bvp, st.t1->data(),
                         cot_cc.bar_b_ov.data() + p * ov, 1.0, 1.0, plan);
      }
    }

    solve_sparse_ccsd_lambda_and_pullback(st, options, st.use_cc_lfit ? nullptr : &cc_cache,
                                          st.use_cc_lfit ? &local_cc_cache : nullptr, de_dt1,
                                          de_dt2, pno_adj_cc, cot_cc, result.ccsd_lambda_iterations,
                                          result.ccsd_lambda_residual_norm, rev_flops
#if GENERATIVEQC_HAS_CUDA
                                          ,
                                          &rev_cuda_tel
#endif
    );
    result.timing.reverse_ccsd_lambda_sec += elapsed_sec(t_cc_rev, Clock::now());

    const auto t_lmp2_cc = Clock::now();
    std::size_t lmp2_adj_cc_iters = 0;
    pullback_lmp2_pno_pao_and_fit(st, options, pno_adj_cc.bar_q_pno, pno_adj_cc.bar_w_pno,
                                  pno_adj_cc.bar_pno_occ, pno_adj_cc.bar_k_pno,
                                  pno_adj_cc.bar_t0_pno, pno_adj_cc.bar_w_cc_pair,
                                  /*mp2_total_weight=*/1.0, /*mp2_retained_weight=*/-1.0, cot_cc,
                                  lmp2_adj_cc_iters, rev_flops);
    result.timing.reverse_lmp2_sec += elapsed_sec(t_lmp2_cc, Clock::now());

    const auto t_cphf_cc = Clock::now();
    double cpl_res_cc = 0.0;
    const auto grad_ccsd =
        assemble_sparse_nuclear_gradient(st, options, cot_cc, cpl_res_cc, rev_flops);
    result.timing.reverse_cphf_cpl_sec += elapsed_sec(t_cphf_cc, Clock::now());
    result.stats.cpl_residual_norm = std::max(result.stats.cpl_residual_norm, cpl_res_cc);

    result.cc_increment_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      result.cc_increment_forces[c] = (-grad_ccsd[c]) - result.mp2_forces[c];
    }
  }

  // 4. Sparse (T0)/(T1) triples forces (relaxed through CCSD Lambda, LMP2/PNO/PAO, CPL, & CPHF)!
  result.triples_forces.assign(ncoord, 0.0);
  if (options.triples_model != SmoothTriplesModel::None && !st.triples->empty()) {
    std::size_t trip_ws_bytes = 0;
    for (const auto& tr : *st.triples) {
      const std::size_t rt3 = tr.r_tno * tr.r_tno * tr.r_tno;
      trip_ws_bytes += 3 * rt3 * sizeof(double);
    }
    check_rev_budget(cc_cache_est_bytes + cc_stage_rev_bytes + trip_ws_bytes,
                     "reverse triples/Lambda allocation");
    const auto t_trip_rev = Clock::now();
    SparseOrbitalDomainCotangents cot_trip;
    cot_trip.init(st, /*include_ccsd=*/true);
    auto pno_adj_trip = init_pno_adj();

    pullback_sparse_triples(st, options, pno_adj_trip, cot_trip, result.triples_lambda_iterations,
                            rev_flops, &result.timing
#if GENERATIVEQC_HAS_CUDA
                            ,
                            &rev_cuda_tel
#endif
    );
    result.timing.reverse_triples_sec = elapsed_sec(t_trip_rev, Clock::now());

    // Relax triples (bar_t1, bar_t2_pno) through the sparse CCSD Lambda operator!
    const auto t_cc_trip = Clock::now();
    std::size_t trip_cc_lam_iters = 0;
    double trip_cc_lam_rms = 0.0;
    solve_sparse_ccsd_lambda_and_pullback(
        st, options, st.use_cc_lfit ? nullptr : &cc_cache,
        st.use_cc_lfit ? &local_cc_cache : nullptr, pno_adj_trip.bar_t1, pno_adj_trip.bar_t2_pno,
        pno_adj_trip, cot_trip, trip_cc_lam_iters, trip_cc_lam_rms, rev_flops
#if GENERATIVEQC_HAS_CUDA
        ,
        &rev_cuda_tel
#endif
    );
    result.timing.reverse_ccsd_lambda_sec += elapsed_sec(t_cc_trip, Clock::now());

    const auto t_lmp2_trip = Clock::now();
    std::size_t lmp2_adj_trip_iters = 0;
    pullback_lmp2_pno_pao_and_fit(st, options, pno_adj_trip.bar_q_pno, pno_adj_trip.bar_w_pno,
                                  pno_adj_trip.bar_pno_occ, pno_adj_trip.bar_k_pno,
                                  pno_adj_trip.bar_t0_pno, pno_adj_trip.bar_w_cc_pair,
                                  /*mp2_total_weight=*/0.0, /*mp2_retained_weight=*/0.0, cot_trip,
                                  lmp2_adj_trip_iters, rev_flops);
    result.timing.reverse_lmp2_sec += elapsed_sec(t_lmp2_trip, Clock::now());

    const auto t_cphf_trip = Clock::now();
    double cpl_res_trip = 0.0;
    const auto grad_trip =
        assemble_sparse_nuclear_gradient(st, options, cot_trip, cpl_res_trip, rev_flops);
    result.timing.reverse_cphf_cpl_sec += elapsed_sec(t_cphf_trip, Clock::now());
    result.stats.cpl_residual_norm = std::max(result.stats.cpl_residual_norm, cpl_res_trip);

    for (std::size_t c = 0; c < ncoord; ++c) result.triples_forces[c] = -grad_trip[c];
  }

  result.corr_forces.assign(ncoord, 0.0);
  result.total_forces.assign(ncoord, 0.0);
  for (std::size_t c = 0; c < ncoord; ++c) {
    result.corr_forces[c] =
        result.mp2_forces[c] + result.cc_increment_forces[c] + result.triples_forces[c];
    result.total_forces[c] = result.hf_forces[c] + result.corr_forces[c];
  }
#if GENERATIVEQC_HAS_CUDA
  if (options.use_cuda) flush_rev_cuda_telemetry();
#endif
  result.stats.reverse_contraction_flops = rev_flops;
  result.stats.reverse_peak_bytes = rev_peak_bytes;
  result.timing.reverse_total_sec = elapsed_sec(t_rev_start, Clock::now());
}

}  // namespace generativeqc::local_cc::sparse_detail
