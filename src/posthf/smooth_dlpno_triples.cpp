#include "posthf/smooth_dlpno_triples.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "f12/generated_smooth_local_triples_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
#include "posthf/smooth_dlpno_internal.hpp"

namespace generativeqc::local_cc {
namespace {

using namespace detail;

// Apply full S_3 simultaneous permutation sum P_6 over ((i,a), (j,b), (k,c)).
// Because S_3 is closed under inversion, P_6 is exactly self-adjoint (P_6^T = P_6).
std::vector<double> apply_p6_sym(const std::vector<double>& src, std::size_t n_occ,
                                 std::size_t n_vir) {
  const std::size_t oo = n_occ * n_occ;
  const std::size_t vv = n_vir * n_vir;
  const std::size_t vvv = vv * n_vir;
  std::vector<double> dst(oo * n_occ * vvv, 0.0);
  auto idx = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t a, std::size_t b,
                 std::size_t c) {
    return ((i * n_occ + j) * n_occ + k) * vvv + (a * n_vir + b) * n_vir + c;
  };
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            for (std::size_t c = 0; c < n_vir; ++c) {
              dst[ijk * vvv + (a * n_vir + b) * n_vir + c] =
                  src[idx(i, j, k, a, b, c)] + src[idx(i, k, j, a, c, b)] +
                  src[idx(j, i, k, b, a, c)] + src[idx(j, k, i, b, c, a)] +
                  src[idx(k, i, j, c, a, b)] + src[idx(k, j, i, c, b, a)];
            }
          }
        }
      }
    }
  }
  return dst;
}

struct TripleFitCache {
  std::size_t u0{0};
  std::size_t u1{0};
  std::size_t u2{0};
  // Compact active-domain solve state (retained ONLY when need_adjoints is true; empty for
  // energy-only evaluations so no per-triple auxiliary matrices stay live).
  std::vector<std::size_t> active_indices;  // [m]
  std::vector<double> w_act;                // [m]
  std::vector<double> c_act;                // [m, m] M_act^{-1} or G^{1/2} H_m^{-1} G^{1/2}
  std::vector<double> k_fit_act;            // [m, m] W_act * C_act * W_act
  bool used_projected_subspace{false};      // true when global DF metric truncated modes
  bool all_unit_weights{false};             // true when m == naux and every w_a == 1.0
  std::vector<double> e_ov_t;               // [m, 3 * n_vir]
  std::vector<double> e_oo_t;               // [m, n_occ * 3]
  std::vector<double> e_vv_t;               // [m, vv]
  std::vector<double> k_eov_t;              // [m, 3 * n_vir]
  std::vector<double> g_ovov_t;             // [3 * n_vir, 3 * n_vir]
  std::vector<double> g_vvov_t;             // [vv, 3 * n_vir]
  std::vector<double> g_ooov_t;             // [n_occ * 3, 3 * n_vir]
};

struct GlobalRetainedMetricSubspace {
  bool truncated{false};
  std::size_t naux{0};
  std::size_t r_kept{0};
  std::vector<bool> is_kept;        // [naux]
  std::vector<double> p_proj;       // S_kept S_kept^T [naux, naux] (shared across all triples)
  std::vector<double> j_kept;       // S_kept diag(lambda_kept) S_kept^T [naux, naux] (shared)
  std::vector<double> j_kept_pinv;  // S_kept diag(1 / lambda_kept) S_kept^T [naux, naux] (shared)
};

GlobalRetainedMetricSubspace build_retained_metric_subspace(
    const tensor::CpuSymmetricEigenResult* j_eig, const std::vector<std::size_t>* j_kept,
    std::size_t naux, const tensor::CpuLinalgPlan& plan) {
  GlobalRetainedMetricSubspace sub{};
  sub.naux = naux;
  if (j_eig == nullptr || j_kept == nullptr || j_kept->size() >= naux || j_kept->empty()) {
    return sub;
  }
  sub.truncated = true;
  sub.r_kept = j_kept->size();
  sub.is_kept.assign(naux, false);
  std::vector<double> s_kept(naux * sub.r_kept, 0.0);
  std::vector<double> s_scaled(naux * sub.r_kept, 0.0);
  std::vector<double> s_inv(naux * sub.r_kept, 0.0);
  for (std::size_t col = 0; col < sub.r_kept; ++col) {
    const std::size_t k = (*j_kept)[col];
    sub.is_kept[k] = true;
    const double lam = j_eig->values[k];
    const double inv_lam = 1.0 / lam;
    for (std::size_t p = 0; p < naux; ++p) {
      const double u = j_eig->vectors[p * naux + k];
      s_kept[p * sub.r_kept + col] = u;
      s_scaled[p * sub.r_kept + col] = u * lam;
      s_inv[p * sub.r_kept + col] = u * inv_lam;
    }
  }
  sub.p_proj.assign(naux * naux, 0.0);
  sub.j_kept.assign(naux * naux, 0.0);
  sub.j_kept_pinv.assign(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'T', naux, naux, sub.r_kept, s_kept.data(), s_kept.data(),
                   sub.p_proj.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', naux, naux, sub.r_kept, s_scaled.data(), s_kept.data(),
                   sub.j_kept.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', naux, naux, sub.r_kept, s_inv.data(), s_kept.data(),
                   sub.j_kept_pinv.data(), 1.0, 0.0, plan);
  return sub;
}

TripleFitCache build_triple_local_fit(
    std::size_t u0, std::size_t u1, std::size_t u2, const std::vector<double>& j_ao,
    const GlobalRetainedMetricSubspace& sub, const std::vector<int>& aux_atoms, std::size_t n_atoms,
    const std::vector<double>& w_fit_i, double gamma, std::size_t n_occ, std::size_t n_vir,
    std::size_t naux, const std::vector<double>& e_oo, const std::vector<double>& e_ov,
    const std::vector<double>& e_vv, bool need_adjoints, const tensor::CpuLinalgPlan& plan) {
  const std::size_t vv = n_vir * n_vir;
  const std::size_t v3 = 3 * n_vir;
  const std::size_t o3 = 3 * n_occ;
  TripleFitCache out{};
  out.u0 = u0;
  out.u1 = u1;
  out.u2 = u2;
  out.g_ovov_t.assign(v3 * v3, 0.0);
  out.g_vvov_t.assign(vv * v3, 0.0);
  out.g_ooov_t.assign(o3 * v3, 0.0);

  std::size_t m_active = 0;
  bool all_unit = true;
  for (std::size_t p = 0; p < naux; ++p) {
    const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
    const double wi = w_fit_i[u0 * n_atoms + atom];
    const double wj = w_fit_i[u1 * n_atoms + atom];
    const double wk = w_fit_i[u2 * n_atoms + atom];
    const double w_ijk = 1.0 - (1.0 - wi) * (1.0 - wj) * (1.0 - wk);
    if (w_ijk > 0.0) {
      ++m_active;
      if (w_ijk < 1.0) all_unit = false;
    } else {
      all_unit = false;
    }
  }
  if (m_active == 0) return out;

  std::vector<std::size_t> active_indices;
  std::vector<double> w_act;
  active_indices.reserve(m_active);
  w_act.reserve(m_active);
  for (std::size_t p = 0; p < naux; ++p) {
    const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
    const double wi = w_fit_i[u0 * n_atoms + atom];
    const double wj = w_fit_i[u1 * n_atoms + atom];
    const double wk = w_fit_i[u2 * n_atoms + atom];
    const double w_ijk = 1.0 - (1.0 - wi) * (1.0 - wj) * (1.0 - wk);
    if (w_ijk > 0.0) {
      active_indices.push_back(p);
      w_act.push_back(w_ijk);
    }
  }
  const std::size_t m = active_indices.size();
  out.all_unit_weights = all_unit && (m == naux);

  std::vector<double> c_act(m * m, 0.0);
  std::vector<double> k_fit_act(m * m, 0.0);
  if (sub.truncated) {
    out.used_projected_subspace = true;
    if (out.all_unit_weights) {
      // Exact saturated all-unit endpoint: recover global J_kept^+ directly with zero gamma
      // dependence or cancellation even for arbitrarily extreme gamma.
      c_act = sub.j_kept_pinv;
    } else {
      // Active-domain Schur/Woodbury reduction assembled as a cancellation-free sum of PSD terms:
      //   H_m = G^{1/2} W_act J_kept_AA W_act G^{1/2}
      //         + gamma * [ (I_m - G) + G^{1/2} diag((1 - w_a)(1 + w_a)) G^{1/2} ].
      std::vector<double> g_sub(m * m, 0.0), wjw(m * m, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        const std::size_t pa = active_indices[a];
        for (std::size_t b = 0; b < m; ++b) {
          const std::size_t pb = active_indices[b];
          g_sub[a * m + b] = 0.5 * (sub.p_proj[pa * naux + pb] + sub.p_proj[pb * naux + pa]);
          const double jab = 0.5 * (sub.j_kept[pa * naux + pb] + sub.j_kept[pb * naux + pa]);
          wjw[a * m + b] = w_act[a] * jab * w_act[b];
        }
      }
      const auto g_eig = tensor::cpu_symmetric_eigen(g_sub, m, plan);
      std::vector<double> v_s(m * m, 0.0), g_sqrt(m * m, 0.0);
      for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t k = 0; k < m; ++k) {
          const double sr = (g_eig.values[k] > 0.0) ? std::sqrt(g_eig.values[k]) : 0.0;
          v_s[row * m + k] = g_eig.vectors[row * m + k] * sr;
        }
      }
      tensor::cpu_gemm('N', 'T', m, m, m, v_s.data(), g_eig.vectors.data(), g_sqrt.data(), 1.0, 0.0,
                       plan);
      std::vector<double> tmp_hb(m * m, 0.0), h_mat(m * m, 0.0);
      tensor::cpu_gemm('N', 'N', m, m, m, g_sqrt.data(), wjw.data(), tmp_hb.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', m, m, m, tmp_hb.data(), g_sqrt.data(), h_mat.data(), 1.0, 0.0,
                       plan);
      std::vector<double> g_reg(m * m, 0.0), reg_m(m * m, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        const double one_m_w2 = (1.0 - w_act[a]) * (1.0 + w_act[a]);
        for (std::size_t b = 0; b < m; ++b) {
          g_reg[a * m + b] = g_sqrt[a * m + b] * one_m_w2;
        }
      }
      tensor::cpu_gemm('T', 'N', m, m, m, g_sqrt.data(), g_reg.data(), reg_m.data(), 1.0, 0.0,
                       plan);
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t b = 0; b < m; ++b) {
          const double id_m_g = ((a == b) ? 1.0 : 0.0) - g_sub[a * m + b];
          h_mat[a * m + b] += gamma * (id_m_g + reg_m[a * m + b]);
        }
      }
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t b = a + 1; b < m; ++b) {
          const double s = 0.5 * (h_mat[a * m + b] + h_mat[b * m + a]);
          h_mat[a * m + b] = h_mat[b * m + a] = s;
        }
      }
      std::vector<double> chol = h_mat;
      if (tensor::cpu_cholesky_lower(chol.data(), m, plan) == 0) {
        std::vector<double> y0 = g_sqrt;
        tensor::cpu_trsm('L', 'L', 'N', 'N', m, m, chol.data(), y0.data(), 1.0, plan);
        tensor::cpu_gemm('T', 'N', m, m, m, y0.data(), y0.data(), c_act.data(), 1.0, 0.0, plan);
      } else {
        const auto eig = tensor::cpu_symmetric_eigen(std::move(h_mat), m, plan);
        const double max_eval = std::max(gamma, eig.values.empty() ? 0.0 : eig.values.back());
        const double cut = 1.0e-15 * max_eval;
        std::vector<double> vs(m * m, 0.0), h_inv(m * m, 0.0);
        for (std::size_t row = 0; row < m; ++row) {
          for (std::size_t k = 0; k < m; ++k) {
            vs[row * m + k] =
                eig.vectors[row * m + k] * (eig.values[k] > cut ? (1.0 / eig.values[k]) : 0.0);
          }
        }
        tensor::cpu_gemm('N', 'T', m, m, m, vs.data(), eig.vectors.data(), h_inv.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'N', m, m, m, g_sqrt.data(), h_inv.data(), tmp_hb.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'N', m, m, m, tmp_hb.data(), g_sqrt.data(), c_act.data(), 1.0, 0.0,
                         plan);
      }
    }
  } else {
    std::vector<double> m_mat(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      const std::size_t pa = active_indices[a];
      for (std::size_t b = 0; b < m; ++b) {
        const std::size_t pb = active_indices[b];
        const double jab = 0.5 * (j_ao[pa * naux + pb] + j_ao[pb * naux + pa]);
        m_mat[a * m + b] = w_act[a] * jab * w_act[b];
      }
      m_mat[a * m + a] += gamma * (1.0 - w_act[a] * w_act[a]);
    }
    // Full-rank global metric J: M_act = W_act J_act W_act + gamma (I - W_act^2) is strictly SPD
    // for every w in (0, 1]^m, so exact Cholesky has zero spectral cutoffs and zero rank jumps.
    std::vector<double> chol = m_mat;
    if (tensor::cpu_cholesky_lower(chol.data(), m, plan) == 0) {
      for (std::size_t a = 0; a < m; ++a) c_act[a * m + a] = 1.0;
      tensor::cpu_trsm('L', 'L', 'N', 'N', m, m, chol.data(), c_act.data(), 1.0, plan);
      tensor::cpu_trsm('L', 'L', 'T', 'N', m, m, chol.data(), c_act.data(), 1.0, plan);
    } else {
      const auto eig = tensor::cpu_symmetric_eigen(std::move(m_mat), m, plan);
      const double max_eval = std::max(gamma, eig.values.empty() ? 0.0 : eig.values.back());
      const double cut = 1.0e-15 * max_eval;
      std::vector<double> vs(m * m, 0.0);
      for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t k = 0; k < m; ++k) {
          vs[r * m + k] =
              eig.vectors[r * m + k] * (eig.values[k] > cut ? (1.0 / eig.values[k]) : 0.0);
        }
      }
      tensor::cpu_gemm('N', 'T', m, m, m, vs.data(), eig.vectors.data(), c_act.data(), 1.0, 0.0,
                       plan);
    }
  }
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      k_fit_act[a * m + b] = w_act[a] * c_act[a * m + b] * w_act[b];
    }
  }

  const std::size_t u_arr[3] = {u0, u1, u2};
  std::vector<double> e_ov_t(m * v3, 0.0);
  std::vector<double> e_oo_t(m * o3, 0.0);
  std::vector<double> e_vv_t(m * vv, 0.0);
  for (std::size_t q = 0; q < m; ++q) {
    const std::size_t p = active_indices[q];
    for (std::size_t s = 0; s < 3; ++s) {
      std::copy_n(e_ov.data() + (p * n_occ + u_arr[s]) * n_vir, n_vir,
                  e_ov_t.data() + q * v3 + s * n_vir);
      for (std::size_t l = 0; l < n_occ; ++l) {
        e_oo_t[q * o3 + (l * 3 + s)] = e_oo[(p * n_occ + l) * n_occ + u_arr[s]];
      }
    }
    std::copy_n(e_vv.data() + p * vv, vv, e_vv_t.data() + q * vv);
  }
  std::vector<double> k_eov_t(m * v3, 0.0);
  tensor::cpu_gemm('N', 'N', m, v3, m, k_fit_act.data(), e_ov_t.data(), k_eov_t.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('T', 'N', v3, v3, m, e_ov_t.data(), k_eov_t.data(), out.g_ovov_t.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', vv, v3, m, e_vv_t.data(), k_eov_t.data(), out.g_vvov_t.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', o3, v3, m, e_oo_t.data(), k_eov_t.data(), out.g_ooov_t.data(), 1.0,
                   0.0, plan);
  if (need_adjoints) {
    out.active_indices = std::move(active_indices);
    out.w_act = std::move(w_act);
    out.c_act = std::move(c_act);
    out.k_fit_act = std::move(k_fit_act);
    out.e_ov_t = std::move(e_ov_t);
    out.e_oo_t = std::move(e_oo_t);
    out.e_vv_t = std::move(e_vv_t);
    out.k_eov_t = std::move(k_eov_t);
  }
  return out;
}

SmoothTriplesHookOutput evaluate_local_triples(const SmoothTriplesHookInput& in,
                                               const SmoothLocalTriplesOptions& opts,
                                               bool need_adjoints) {
  SmoothTriplesHookOutput out{};
  if (opts.model == SmoothTriplesModel::None) {
    return out;
  }

  const std::size_t n_atoms = in.n_atoms;
  const std::size_t n_occ = in.n_occ;
  const std::size_t n_vir = in.n_vir;
  const std::size_t naux = in.naux;
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ooo = oo * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;
  const std::size_t vvv = vv * n_vir;
  const auto& plan = *in.plan;
  std::size_t& work_acc = *in.work_acc;
  const auto& d_atom = *in.d_atom;
  const auto& pair_dens = *in.pair_densities;
  const auto& w_eff = *in.w_eff;
  const auto& b_loc = *in.b_loc;
  const auto& f_loc = *in.f_loc;
  const auto& t1 = *in.t1;
  const auto& t2 = *in.t2;

  namespace t_aot = generativeqc::cc::smooth_local_triples_aot;
  const std::size_t t_arena_sz = std::max({
      t_aot::smooth_triples_apply_q_arena_elements(n_vir),
      t_aot::smooth_triples_apply_q_vjp_arena_elements(n_vir),
      t_aot::smooth_triples_spin_energy_arena_elements(n_vir),
      t_aot::smooth_triples_spin_energy_vjp_arena_elements(n_vir),
  });
  std::vector<double> t_arena(t_arena_sz, 0.0);

  // 1. Extract localized DF factors b_oo, b_ov, b_vv and form g_ovov, g_vvov, g_ooov
  //    (or per-unique-triple regularized local DF factors when enable_triple_local_fitting).
  const bool use_trip_fit = opts.enable_triple_local_fitting;
  std::vector<double> b_oo, b_ov, b_vv;
  std::vector<double> g_ovov, g_vvov, g_ooov;
  std::vector<double> e_oo, e_ov, e_vv;
  std::vector<double> w_fit_i;
  const GlobalRetainedMetricSubspace retained_sub =
      use_trip_fit ? build_retained_metric_subspace(in.j_eig, in.j_kept, naux, plan)
                   : GlobalRetainedMetricSubspace{};
  std::vector<TripleFitCache> triple_fits;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::size_t> unique_trip_id;

  auto map_ordered_triple = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t& tid_out,
                                int slots_out[3]) {
    std::pair<std::size_t, int> arr[3] = {{i, 0}, {j, 1}, {k, 2}};
    std::sort(arr, arr + 3, [](const auto& a, const auto& b) { return a.first < b.first; });
    tid_out = unique_trip_id.at({arr[0].first, arr[1].first, arr[2].first});
    for (int s = 0; s < 3; ++s) slots_out[arr[s].second] = s;
  };

  if (!use_trip_fit) {
    b_oo.assign(naux * oo, 0.0);
    b_ov.assign(naux * ov, 0.0);
    b_vv.assign(naux * vv, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_loc.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          b_oo[(p * n_occ + i) * n_occ + j] = bp[i * n_mo + j];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          b_ov[(p * n_occ + i) * n_vir + a] = bp[i * n_mo + (n_occ + a)];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          b_vv[(p * n_vir + a) * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
        }
      }
    }
    g_ovov.assign(ov * ov, 0.0);
    g_vvov.assign(vv * ov, 0.0);
    g_ooov.assign(oo * ov, 0.0);
    tensor::cpu_gemm('T', 'N', ov, ov, naux, b_ov.data(), b_ov.data(), g_ovov.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', vv, ov, naux, b_vv.data(), b_ov.data(), g_vvov.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', oo, ov, naux, b_oo.data(), b_ov.data(), g_ooov.data(), 1.0, 0.0,
                     plan);
  } else {
    if (in.aux_atoms == nullptr || in.j_ao == nullptr || in.three_center_ao == nullptr ||
        in.l_occ == nullptr || in.c_vir == nullptr) {
      throw std::invalid_argument("SmoothLocalTriples triple_local_fitting missing AO DF inputs");
    }
    const std::size_t nbf = in.nbf;
    const std::size_t nbf_sq = nbf * nbf;
    e_oo.assign(naux * oo, 0.0);
    e_ov.assign(naux * ov, 0.0);
    e_vv.assign(naux * vv, 0.0);
    std::vector<double> ao_slice(nbf_sq, 0.0), half_o(nbf * n_occ, 0.0), half_v(nbf * n_vir, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = (*in.three_center_ao)[(mu * nbf + nu) * naux + p];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ao_slice.data(), in.l_occ->data(), half_o.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, ao_slice.data(), in.c_vir->data(), half_v.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, in.l_occ->data(), half_o.data(),
                       e_oo.data() + p * oo, 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_occ, n_vir, nbf, in.l_occ->data(), half_v.data(),
                       e_ov.data() + p * ov, 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, nbf, in.c_vir->data(), half_v.data(),
                       e_vv.data() + p * vv, 1.0, 0.0, plan);
    }

    w_fit_i.assign(n_occ * n_atoms, 1.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        w_fit_i[i * n_atoms + atom] =
            quintic_smoothstep(d_atom[i * n_atoms + atom], opts.triple_fit_lo, opts.triple_fit_hi);
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = i; j < n_occ; ++j) {
        for (std::size_t k = j; k < n_occ; ++k) {
          unique_trip_id[{i, j, k}] = triple_fits.size();
          triple_fits.push_back(build_triple_local_fit(
              i, j, k, *in.j_ao, retained_sub, *in.aux_atoms, n_atoms, w_fit_i,
              opts.triple_fit_gamma, n_occ, n_vir, naux, e_oo, e_ov, e_vv, need_adjoints, plan));
        }
      }
    }
  }

  // 2. Smooth occupied-triple screening w_trip[i, j, k] on SO(3)-invariant
  //    s_trip[ijk] = sum_A d_atom[i, A] * d_atom[j, A] * d_atom[k, A] >= 0.
  std::vector<double> s_trip(ooo, 0.0);
  std::vector<double> w_trip(ooo, 1.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        double acc = 0.0;
        for (std::size_t atom = 0; atom < n_atoms; ++atom) {
          acc +=
              d_atom[i * n_atoms + atom] * d_atom[j * n_atoms + atom] * d_atom[k * n_atoms + atom];
        }
        s_trip[ijk] = acc;
        if (opts.enable_triple_screening) {
          w_trip[ijk] = quintic_smoothstep(acc, opts.triple_lo, opts.triple_hi);
        }
        if (w_trip[ijk] > 0.0) ++out.active_triple_count;
        if (!opts.enable_triple_screening || acc >= opts.triple_hi) ++out.hard_triple_count;
      }
    }
  }

  // 3. Build triple natural orbital (TNO) density D_ijk = (D_ij + D_ik + D_jk)/3, smooth TNO
  //    filter W_tno[ijk], pair-union U_pair[ijk] = (W_eff_ij + W_eff_ik + W_eff_jk)/3, and
  //    combined symmetric triple virtual filter Q_ijk = U_pair * W_tno * U_pair.
  //    At the pure-MP2 endpoint (W_eff == 0), U_pair == 0 => Q_ijk == 0 => E_3 == 0 & F_3 == 0!
  std::vector<tensor::CpuSymmetricEigenResult> tno_eigs(ooo);
  std::vector<std::vector<double>> u_pair(ooo, std::vector<double>(vv, 0.0));
  std::vector<std::vector<double>> w_tno(ooo, std::vector<double>(vv, 0.0));
  std::vector<std::vector<double>> q_trip(ooo, std::vector<double>(vv, 0.0));
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const std::size_t ij = i * n_occ + j;
        const std::size_t ik = i * n_occ + k;
        const std::size_t jk = j * n_occ + k;

        for (std::size_t ab = 0; ab < vv; ++ab) {
          u_pair[ijk][ab] = (w_eff[ij][ab] + w_eff[ik][ab] + w_eff[jk][ab]) / 3.0;
        }

        if (!opts.enable_tno_filter) {
          for (std::size_t a = 0; a < n_vir; ++a) w_tno[ijk][a * n_vir + a] = 1.0;
          out.hard_tno_rank_sum += n_vir;
        } else {
          std::vector<double> d_tno(vv, 0.0);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            d_tno[ab] = (pair_dens[ij][ab] + pair_dens[ik][ab] + pair_dens[jk][ab]) / 3.0;
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = a + 1; b < n_vir; ++b) {
              const double s = 0.5 * (d_tno[a * n_vir + b] + d_tno[b * n_vir + a]);
              d_tno[a * n_vir + b] = s;
              d_tno[b * n_vir + a] = s;
            }
          }
          tno_eigs[ijk] = tensor::cpu_symmetric_eigen(std::move(d_tno), n_vir, plan);
          std::vector<double> vw(vv, 0.0);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t p = 0; p < n_vir; ++p) {
              const double occ_n = tno_eigs[ijk].values[p];
              const double wv = quintic_smoothstep(occ_n, opts.tno_lo, opts.tno_hi);
              vw[a * n_vir + p] = tno_eigs[ijk].vectors[a * n_vir + p] * wv;
            }
          }
          for (std::size_t p = 0; p < n_vir; ++p) {
            const double occ_n = tno_eigs[ijk].values[p];
            if (occ_n >= opts.tno_hi) ++out.hard_tno_rank_sum;
            const double wv = quintic_smoothstep(occ_n, opts.tno_lo, opts.tno_hi);
            if (wv > 1.0e-3 && wv < 1.0 - 1.0e-3) ++out.partial_tno_count;
          }
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, vw.data(), tno_eigs[ijk].vectors.data(),
                           w_tno[ijk].data(), 1.0, 0.0, plan);
        }

        // Q_ijk = U_pair * W_tno * U_pair^T (symmetric PSD, spectrum in [0, 1]).
        std::vector<double> tmp(vv, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, u_pair[ijk].data(), w_tno[ijk].data(),
                         tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), u_pair[ijk].data(),
                         q_trip[ijk].data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = a + 1; b < n_vir; ++b) {
            const double s = 0.5 * (q_trip[ijk][a * n_vir + b] + q_trip[ijk][b * n_vir + a]);
            q_trip[ijk][a * n_vir + b] = s;
            q_trip[ijk][b * n_vir + a] = s;
          }
        }
      }
    }
  }

  // 4. Raw connected numerator w_raw[i,j,k,a,b,c] -> W = P_6(w_raw) and V = W + disconnected T1.
  std::vector<double> w_raw(ooo * vvv, 0.0);
  if (!use_trip_fit) {
    // Term 1: sum_d t2[i, j, a, d] * g_vvov[b, d, k, c].
    std::vector<double> g_kc_bd(ov * vv, 0.0);
    for (std::size_t kc = 0; kc < ov; ++kc) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t d = 0; d < n_vir; ++d) {
          g_kc_bd[kc * vv + b * n_vir + d] = g_vvov[(b * n_vir + d) * ov + kc];
        }
      }
    }
    std::vector<double> tmp_ab(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* t_ij = t2.data() + (i * n_occ + j) * vv;
        for (std::size_t k = 0; k < n_occ; ++k) {
          double* wr_ijk = w_raw.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t c = 0; c < n_vir; ++c) {
            const double* g_bd = g_kc_bd.data() + (k * n_vir + c) * vv;
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t_ij, g_bd, tmp_ab.data(), 1.0, 0.0,
                             plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                wr_ijk[(a * n_vir + b) * n_vir + c] += tmp_ab[a * n_vir + b];
              }
            }
          }
          // Term 2: -sum_l t2[i, l, a, b] * g_ooov[l, j, k, c].
          for (std::size_t l = 0; l < n_occ; ++l) {
            const double* t_il = t2.data() + (i * n_occ + l) * vv;
            for (std::size_t c = 0; c < n_vir; ++c) {
              const double g_ljkc = g_ooov[(l * n_occ + j) * ov + (k * n_vir + c)];
              for (std::size_t ab = 0; ab < vv; ++ab) {
                wr_ijk[ab * n_vir + c] -= t_il[ab] * g_ljkc;
              }
            }
          }
        }
      }
    }
  } else {
    const std::size_t v3 = 3 * n_vir;
    std::vector<double> g_bd(vv, 0.0), tmp_ab(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* t_ij = t2.data() + (i * n_occ + j) * vv;
        for (std::size_t k = 0; k < n_occ; ++k) {
          std::size_t tid = 0;
          int slots[3] = {0, 1, 2};
          map_ordered_triple(i, j, k, tid, slots);
          const auto& tf = triple_fits[tid];
          double* wr_ijk = w_raw.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t c = 0; c < n_vir; ++c) {
            const std::size_t sc = static_cast<std::size_t>(slots[2]) * n_vir + c;
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t d = 0; d < n_vir; ++d) {
                g_bd[b * n_vir + d] = tf.g_vvov_t[(b * n_vir + d) * v3 + sc];
              }
            }
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t_ij, g_bd.data(), tmp_ab.data(), 1.0,
                             0.0, plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                wr_ijk[(a * n_vir + b) * n_vir + c] += tmp_ab[a * n_vir + b];
              }
            }
          }
          for (std::size_t l = 0; l < n_occ; ++l) {
            const double* t_il = t2.data() + (i * n_occ + l) * vv;
            const std::size_t lsj = l * 3 + static_cast<std::size_t>(slots[1]);
            for (std::size_t c = 0; c < n_vir; ++c) {
              const std::size_t sc = static_cast<std::size_t>(slots[2]) * n_vir + c;
              const double g_ljkc = tf.g_ooov_t[lsj * v3 + sc];
              for (std::size_t ab = 0; ab < vv; ++ab) {
                wr_ijk[ab * n_vir + c] -= t_il[ab] * g_ljkc;
              }
            }
          }
        }
      }
    }
  }

  const std::vector<double> w_full = apply_p6_sym(w_raw, n_occ, n_vir);
  std::vector<double> v_full = w_full;
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        double* v_ijk = v_full.data() + ((i * n_occ + j) * n_occ + k) * vvv;
        if (!use_trip_fit) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            const double t1_ia = t1[i * n_vir + a];
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double t1_jb = t1[j * n_vir + b];
              const double g_iajb = g_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
              for (std::size_t c = 0; c < n_vir; ++c) {
                v_ijk[(a * n_vir + b) * n_vir + c] +=
                    g_iajb * t1[k * n_vir + c] +
                    g_ovov[(i * n_vir + a) * ov + (k * n_vir + c)] * t1_jb +
                    g_ovov[(j * n_vir + b) * ov + (k * n_vir + c)] * t1_ia;
              }
            }
          }
        } else {
          const std::size_t v3 = 3 * n_vir;
          std::size_t tid = 0;
          int slots[3] = {0, 1, 2};
          map_ordered_triple(i, j, k, tid, slots);
          const auto& tf = triple_fits[tid];
          for (std::size_t a = 0; a < n_vir; ++a) {
            const double t1_ia = t1[i * n_vir + a];
            const std::size_t sa = static_cast<std::size_t>(slots[0]) * n_vir + a;
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double t1_jb = t1[j * n_vir + b];
              const std::size_t sb = static_cast<std::size_t>(slots[1]) * n_vir + b;
              const double g_iajb = tf.g_ovov_t[sa * v3 + sb];
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t sc = static_cast<std::size_t>(slots[2]) * n_vir + c;
                v_ijk[(a * n_vir + b) * n_vir + c] += g_iajb * t1[k * n_vir + c] +
                                                      tf.g_ovov_t[sa * v3 + sc] * t1_jb +
                                                      tf.g_ovov_t[sb * v3 + sc] * t1_ia;
              }
            }
          }
        }
      }
    }
  }

  // 5. Apply three-leg smooth triple filter Q_ijk via build-time AOT smooth_triples_apply_q!
  std::vector<double> w_bar(ooo * vvv, 0.0), v_bar(ooo * vvv, 0.0);
  for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
    t_aot::smooth_triples_apply_q_Inputs qin_w{q_trip[ijk].data(), w_full.data() + ijk * vvv};
    const auto qw = t_aot::run_smooth_triples_apply_q_cpu(n_vir, qin_w, t_arena.data(),
                                                          t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
    std::copy_n(qw.y, vvv, w_bar.data() + ijk * vvv);

    t_aot::smooth_triples_apply_q_Inputs qin_v{q_trip[ijk].data(), v_full.data() + ijk * vvv};
    const auto qv = t_aot::run_smooth_triples_apply_q_cpu(n_vir, qin_v, t_arena.data(),
                                                          t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
    std::copy_n(qv.y, vvv, v_bar.data() + ijk * vvv);
  }

  // Diagonal denominators D[ijk, abc] = f_ii + f_jj + f_kk - eps_a - eps_b - eps_c < 0.
  std::vector<double> denom(ooo * vvv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    const double fi = f_loc[i * n_mo + i];
    for (std::size_t j = 0; j < n_occ; ++j) {
      const double fj = f_loc[j * n_mo + j];
      for (std::size_t k = 0; k < n_occ; ++k) {
        const double fk = f_loc[k * n_mo + k];
        double* d_ijk = denom.data() + ((i * n_occ + j) * n_occ + k) * vvv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double ea = f_loc[(n_occ + a) * n_mo + (n_occ + a)];
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double eb = f_loc[(n_occ + b) * n_mo + (n_occ + b)];
            for (std::size_t c = 0; c < n_vir; ++c) {
              const double ec = f_loc[(n_occ + c) * n_mo + (n_occ + c)];
              d_ijk[(a * n_vir + b) * n_vir + c] = fi + fj + fk - ea - eb - ec;
            }
          }
        }
      }
    }
  }

  // 6. Solve triples amplitudes T_3: closed-form (T0) or iterative (T1) with full off-diagonal
  // f_oo!
  std::vector<double> t3(ooo * vvv, 0.0);
  for (std::size_t k = 0; k < ooo * vvv; ++k) {
    t3[k] = w_bar[k] / denom[k];
  }

  auto build_offdiag_coupling = [&](const std::vector<double>& x3) {
    std::vector<double> coup(ooo * vvv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          double* dst = coup.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t m = 0; m < n_occ; ++m) {
            if (m != i) {
              const double fmi = f_loc[m * n_mo + i];
              if (std::abs(fmi) > 1.0e-15) {
                const double* src = x3.data() + ((m * n_occ + j) * n_occ + k) * vvv;
                for (std::size_t v = 0; v < vvv; ++v) dst[v] += fmi * src[v];
              }
            }
            if (m != j) {
              const double fmj = f_loc[m * n_mo + j];
              if (std::abs(fmj) > 1.0e-15) {
                const double* src = x3.data() + ((i * n_occ + m) * n_occ + k) * vvv;
                for (std::size_t v = 0; v < vvv; ++v) dst[v] += fmj * src[v];
              }
            }
            if (m != k) {
              const double fmk = f_loc[m * n_mo + k];
              if (std::abs(fmk) > 1.0e-15) {
                const double* src = x3.data() + ((i * n_occ + j) * n_occ + m) * vvv;
                for (std::size_t v = 0; v < vvv; ++v) dst[v] += fmk * src[v];
              }
            }
          }
        }
      }
    }
    return coup;
  };

  std::vector<double> final_t1_coupling;
  if (opts.model == SmoothTriplesModel::LocalT1) {
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> d_vecs, d_errs;
    std::vector<double> empty_v;
    bool ok = false;
    for (std::size_t iter = 1; iter <= opts.t1_max_iterations; ++iter) {
      final_t1_coupling = build_offdiag_coupling(t3);
      std::vector<double> res3(ooo * vvv, 0.0);
      double rsq = 0.0;
      for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
        t_aot::smooth_triples_apply_q_Inputs qin{q_trip[ijk].data(),
                                                 final_t1_coupling.data() + ijk * vvv};
        const auto qout = t_aot::run_smooth_triples_apply_q_cpu(
            n_vir, qin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
        for (std::size_t v = 0; v < vvv; ++v) {
          const std::size_t pos = ijk * vvv + v;
          const double rval = w_bar[pos] - denom[pos] * t3[pos] - qout.y[v];
          res3[pos] = rval;
          rsq += rval * rval;
        }
      }
      out.triples_iterations = iter;
      if (std::sqrt(rsq / static_cast<double>(ooo * vvv)) < opts.t1_tolerance) {
        ok = true;
        break;
      }
      std::vector<double> dt(ooo * vvv, 0.0);
      for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
        dt[pos] = res3[pos] / denom[pos];
        t3[pos] += dt[pos];
      }
      if (d_vecs.size() == kMaxDiis) {
        d_vecs.erase(d_vecs.begin());
        d_errs.erase(d_errs.begin());
      }
      d_vecs.push_back(t3);
      d_errs.push_back(std::move(dt));
      extrapolate_pulay_diis(d_vecs, d_errs, t3, empty_v, ooo * vvv, 0);
    }
    if (!ok) {
      throw std::runtime_error("SmoothLocalTriples iterative (T1) failed to converge");
    }
  }

  // 7. Evaluate spin-adapted triples energy E_3 and per-active-orbital allocation T_i via AOT!
  double e3 = 0.0;
  std::vector<double> e3_per_triple(ooo, 0.0);
  out.orbital_triples_energies.assign(n_occ, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        t_aot::smooth_triples_spin_energy_Inputs ein{t3.data() + ijk * vvv,
                                                     v_bar.data() + ijk * vvv};
        const auto eout = t_aot::run_smooth_triples_spin_energy_cpu(
            n_vir, ein, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_spin_energy_contraction_work(n_vir);
        e3_per_triple[ijk] = eout.energy[0];
        const double contrib = w_trip[ijk] * eout.energy[0];
        e3 += contrib;
        out.orbital_triples_energies[i] += contrib / 3.0;
        out.orbital_triples_energies[j] += contrib / 3.0;
        out.orbital_triples_energies[k] += contrib / 3.0;
      }
    }
  }
  out.triples_energy = e3;

  if (!need_adjoints) {
    return out;
  }

  // =========================================================================
  // EXACT REVERSE-MODE AD OF LOCAL (T0) AND ITERATIVE (T1) TRIPLES
  // =========================================================================
  out.bar_t1.assign(ov, 0.0);
  out.bar_t2.assign(oo * vv, 0.0);
  out.bar_b_loc.assign(naux * n_mo * n_mo, 0.0);
  out.bar_f_loc.assign(n_mo * n_mo, 0.0);
  out.bar_w_eff.assign(oo * vv, 0.0);
  out.bar_d_pair.assign(oo * vv, 0.0);
  out.bar_d_atom.assign(n_occ * n_atoms, 0.0);

  // Step 7 pullback: AOT smooth_triples_spin_energy_vjp -> bar_t3_direct, bar_v_bar, bar_w_trip!
  // Supports optional per-occupied-orbital Kállay (T+) cotangent weights (c_i + c_j + c_k) / 3.
  const double* w_orb =
      (in.triples_orbital_weights != nullptr && in.triples_orbital_weights->size() == n_occ)
          ? in.triples_orbital_weights->data()
          : nullptr;
  std::vector<double> bar_t3_direct(ooo * vvv, 0.0);
  std::vector<double> bar_v_bar(ooo * vvv, 0.0);
  std::vector<double> bar_w_trip(ooo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const double scale_ijk = w_orb ? ((w_orb[i] + w_orb[j] + w_orb[k]) / 3.0) : 1.0;
        bar_w_trip[ijk] = scale_ijk * e3_per_triple[ijk];
        const double be = scale_ijk * w_trip[ijk];
        t_aot::smooth_triples_spin_energy_vjp_Inputs evin{&be, t3.data() + ijk * vvv,
                                                          v_bar.data() + ijk * vvv};
        const auto evout = t_aot::run_smooth_triples_spin_energy_vjp_cpu(
            n_vir, evin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_spin_energy_vjp_contraction_work(n_vir);
        std::copy_n(evout.bar_t, vvv, bar_t3_direct.data() + ijk * vvv);
        std::copy_n(evout.bar_v, vvv, bar_v_bar.data() + ijk * vvv);
      }
    }
  }

  // Step 6 pullback: (T0) direct OR (T1) iterative Lambda_3 linear adjoint!
  std::vector<double> bar_w_bar(ooo * vvv, 0.0);
  std::vector<std::vector<double>> bar_q(ooo, std::vector<double>(vv, 0.0));
  if (opts.model == SmoothTriplesModel::LocalT0) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          const std::size_t ijk = (i * n_occ + j) * n_occ + k;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t pos = ijk * vvv + (a * n_vir + b) * n_vir + c;
                const double inv_d = 1.0 / denom[pos];
                const double bt = bar_t3_direct[pos];
                bar_w_bar[pos] = bt * inv_d;
                const double bar_d = -bt * t3[pos] * inv_d;
                out.bar_f_loc[i * n_mo + i] += bar_d;
                out.bar_f_loc[j * n_mo + j] += bar_d;
                out.bar_f_loc[k * n_mo + k] += bar_d;
                out.bar_f_loc[(n_occ + a) * n_mo + (n_occ + a)] -= bar_d;
                out.bar_f_loc[(n_occ + b) * n_mo + (n_occ + b)] -= bar_d;
                out.bar_f_loc[(n_occ + c) * n_mo + (n_occ + c)] -= bar_d;
              }
            }
          }
        }
      }
    }
  } else {
    // Iterative Lambda_3 for (T1):
    //   bar_t3_direct[pqr] - D[pqr] lam3[pqr]
    //     - sum_{i!=p} f_pi Phi[iqr] - sum_{j!=q} f_qj Phi[pjr] - sum_{k!=r} f_rk Phi[pqk] = 0
    // where Phi[ijk] = Q_ijk(lam3[ijk]).
    std::vector<double> lam3(ooo * vvv, 0.0);
    for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
      lam3[pos] = bar_t3_direct[pos] / denom[pos];
    }
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> l_vecs, l_errs;
    std::vector<double> empty_v;
    bool lam3_ok = false;
    std::vector<double> phi3(ooo * vvv, 0.0);
    for (std::size_t iter = 1; iter <= opts.t1_max_iterations; ++iter) {
      for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
        t_aot::smooth_triples_apply_q_Inputs qin{q_trip[ijk].data(), lam3.data() + ijk * vvv};
        const auto qout = t_aot::run_smooth_triples_apply_q_cpu(
            n_vir, qin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
        std::copy_n(qout.y, vvv, phi3.data() + ijk * vvv);
      }
      // Since f_loc is symmetric, transpose coupling on Phi is identical to
      // build_offdiag_coupling(Phi)!
      const auto coup_t = build_offdiag_coupling(phi3);
      std::vector<double> rlam(ooo * vvv, 0.0);
      double rsq = 0.0;
      for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
        const double rv = bar_t3_direct[pos] - denom[pos] * lam3[pos] - coup_t[pos];
        rlam[pos] = rv;
        rsq += rv * rv;
      }
      out.triples_lambda_iterations = iter;
      if (std::sqrt(rsq / static_cast<double>(ooo * vvv)) < opts.t1_tolerance) {
        lam3_ok = true;
        break;
      }
      std::vector<double> dl(ooo * vvv, 0.0);
      for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
        dl[pos] = rlam[pos] / denom[pos];
        lam3[pos] += dl[pos];
      }
      if (l_vecs.size() == kMaxDiis) {
        l_vecs.erase(l_vecs.begin());
        l_errs.erase(l_errs.begin());
      }
      l_vecs.push_back(lam3);
      l_errs.push_back(std::move(dl));
      extrapolate_pulay_diis(l_vecs, l_errs, lam3, empty_v, ooo * vvv, 0);
    }
    if (!lam3_ok) {
      throw std::runtime_error("SmoothLocalTriples iterative (T1) Lambda_3 failed to converge");
    }

    // Pull back converged Lambda_3 through R^{(T1)}:
    //   bar_w_bar += lam3
    //   bar_D = -lam3 * t3
    //   -<lam3[ijk], Q_ijk(final_t1_coupling[ijk])> -> bar_Q[ijk] & bar_f_loc[m, i/j/k]!
    bar_w_bar = lam3;
    std::vector<double> neg_lam(vvv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          const std::size_t ijk = (i * n_occ + j) * n_occ + k;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t pos = ijk * vvv + (a * n_vir + b) * n_vir + c;
                const double bar_d = -lam3[pos] * t3[pos];
                out.bar_f_loc[i * n_mo + i] += bar_d;
                out.bar_f_loc[j * n_mo + j] += bar_d;
                out.bar_f_loc[k * n_mo + k] += bar_d;
                out.bar_f_loc[(n_occ + a) * n_mo + (n_occ + a)] -= bar_d;
                out.bar_f_loc[(n_occ + b) * n_mo + (n_occ + b)] -= bar_d;
                out.bar_f_loc[(n_occ + c) * n_mo + (n_occ + c)] -= bar_d;
                neg_lam[(a * n_vir + b) * n_vir + c] = -lam3[pos];
              }
            }
          }
          t_aot::smooth_triples_apply_q_vjp_Inputs qvin{neg_lam.data(), q_trip[ijk].data(),
                                                        final_t1_coupling.data() + ijk * vvv};
          const auto qvout = t_aot::run_smooth_triples_apply_q_vjp_cpu(
              n_vir, qvin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
          work_acc += t_aot::smooth_triples_apply_q_vjp_contraction_work(n_vir);
          for (std::size_t ab = 0; ab < vv; ++ab) bar_q[ijk][ab] += qvout.bar_q[ab];
          // bar_x[v] multiplies final_t1_coupling[ijk, v] = sum f_mi t3[mjk] + ...
          for (std::size_t m = 0; m < n_occ; ++m) {
            if (m != i) {
              const double* src = t3.data() + ((m * n_occ + j) * n_occ + k) * vvv;
              double dot = 0.0;
              for (std::size_t v = 0; v < vvv; ++v) dot += qvout.bar_x[v] * src[v];
              out.bar_f_loc[m * n_mo + i] += dot;
            }
            if (m != j) {
              const double* src = t3.data() + ((i * n_occ + m) * n_occ + k) * vvv;
              double dot = 0.0;
              for (std::size_t v = 0; v < vvv; ++v) dot += qvout.bar_x[v] * src[v];
              out.bar_f_loc[m * n_mo + j] += dot;
            }
            if (m != k) {
              const double* src = t3.data() + ((i * n_occ + j) * n_occ + m) * vvv;
              double dot = 0.0;
              for (std::size_t v = 0; v < vvv; ++v) dot += qvout.bar_x[v] * src[v];
              out.bar_f_loc[m * n_mo + k] += dot;
            }
          }
        }
      }
    }
  }

  // Step 5 pullback: AOT smooth_triples_apply_q_vjp for w_bar = Q(w_full) and v_bar = Q(v_full)!
  std::vector<double> bar_w_full(ooo * vvv, 0.0), bar_v_full(ooo * vvv, 0.0);
  for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
    t_aot::smooth_triples_apply_q_vjp_Inputs qvin_w{bar_w_bar.data() + ijk * vvv,
                                                    q_trip[ijk].data(), w_full.data() + ijk * vvv};
    const auto qvw = t_aot::run_smooth_triples_apply_q_vjp_cpu(
        n_vir, qvin_w, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_vjp_contraction_work(n_vir);
    for (std::size_t ab = 0; ab < vv; ++ab) bar_q[ijk][ab] += qvw.bar_q[ab];
    std::copy_n(qvw.bar_x, vvv, bar_w_full.data() + ijk * vvv);

    t_aot::smooth_triples_apply_q_vjp_Inputs qvin_v{bar_v_bar.data() + ijk * vvv,
                                                    q_trip[ijk].data(), v_full.data() + ijk * vvv};
    const auto qvv = t_aot::run_smooth_triples_apply_q_vjp_cpu(
        n_vir, qvin_v, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_vjp_contraction_work(n_vir);
    for (std::size_t ab = 0; ab < vv; ++ab) bar_q[ijk][ab] += qvv.bar_q[ab];
    std::copy_n(qvv.bar_x, vvv, bar_v_full.data() + ijk * vvv);
  }

  // Step 4 pullback: V = W + disconnected T1 -> W = P_6(w_raw) -> (bar_t1, bar_t2, bar_g_*)!
  std::vector<double> bar_g_ovov, bar_g_vvov, bar_g_ooov;
  std::vector<std::vector<double>> bar_g_ovov_t, bar_g_vvov_t, bar_g_ooov_t;
  if (!use_trip_fit) {
    bar_g_ovov.assign(ov * ov, 0.0);
    bar_g_vvov.assign(vv * ov, 0.0);
    bar_g_ooov.assign(oo * ov, 0.0);
  } else {
    const std::size_t nt = triple_fits.size();
    const std::size_t v3 = 3 * n_vir;
    const std::size_t o3 = 3 * n_occ;
    bar_g_ovov_t.assign(nt, std::vector<double>(v3 * v3, 0.0));
    bar_g_vvov_t.assign(nt, std::vector<double>(vv * v3, 0.0));
    bar_g_ooov_t.assign(nt, std::vector<double>(o3 * v3, 0.0));
  }

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const double* bv = bar_v_full.data() + ijk * vvv;
        double* bw = bar_w_full.data() + ijk * vvv;
        if (!use_trip_fit) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            const std::size_t ia = i * n_vir + a;
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t jb = j * n_vir + b;
              const double g_iajb = g_ovov[ia * ov + jb];
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t kc = k * n_vir + c;
                const double bv_val = bv[(a * n_vir + b) * n_vir + c];
                bw[(a * n_vir + b) * n_vir + c] += bv_val;
                out.bar_t1[kc] += bv_val * g_iajb;
                bar_g_ovov[ia * ov + jb] += bv_val * t1[kc];
                out.bar_t1[jb] += bv_val * g_ovov[ia * ov + kc];
                bar_g_ovov[ia * ov + kc] += bv_val * t1[jb];
                out.bar_t1[ia] += bv_val * g_ovov[jb * ov + kc];
                bar_g_ovov[jb * ov + kc] += bv_val * t1[ia];
              }
            }
          }
        } else {
          const std::size_t v3 = 3 * n_vir;
          std::size_t tid = 0;
          int slots[3] = {0, 1, 2};
          map_ordered_triple(i, j, k, tid, slots);
          const auto& tf = triple_fits[tid];
          auto& bg_ov = bar_g_ovov_t[tid];
          for (std::size_t a = 0; a < n_vir; ++a) {
            const std::size_t ia = i * n_vir + a;
            const std::size_t sa = static_cast<std::size_t>(slots[0]) * n_vir + a;
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t jb = j * n_vir + b;
              const std::size_t sb = static_cast<std::size_t>(slots[1]) * n_vir + b;
              const double g_iajb = tf.g_ovov_t[sa * v3 + sb];
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t kc = k * n_vir + c;
                const std::size_t sc = static_cast<std::size_t>(slots[2]) * n_vir + c;
                const double bv_val = bv[(a * n_vir + b) * n_vir + c];
                bw[(a * n_vir + b) * n_vir + c] += bv_val;
                out.bar_t1[kc] += bv_val * g_iajb;
                bg_ov[sa * v3 + sb] += bv_val * t1[kc];
                out.bar_t1[jb] += bv_val * tf.g_ovov_t[sa * v3 + sc];
                bg_ov[sa * v3 + sc] += bv_val * t1[jb];
                out.bar_t1[ia] += bv_val * tf.g_ovov_t[sb * v3 + sc];
                bg_ov[sb * v3 + sc] += bv_val * t1[ia];
              }
            }
          }
        }
      }
    }
  }

  const std::vector<double> bar_w_raw = apply_p6_sym(bar_w_full, n_occ, n_vir);
  if (!use_trip_fit) {
    std::vector<double> g_kc_bd(ov * vv, 0.0);
    for (std::size_t kc = 0; kc < ov; ++kc) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t d = 0; d < n_vir; ++d) {
          g_kc_bd[kc * vv + b * n_vir + d] = g_vvov[(b * n_vir + d) * ov + kc];
        }
      }
    }
    std::vector<double> bwr_ab(vv, 0.0), bg_bd(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* t_ij = t2.data() + (i * n_occ + j) * vv;
        double* bt_ij = out.bar_t2.data() + (i * n_occ + j) * vv;
        for (std::size_t k = 0; k < n_occ; ++k) {
          const double* bwr = bar_w_raw.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t c = 0; c < n_vir; ++c) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                bwr_ab[a * n_vir + b] = bwr[(a * n_vir + b) * n_vir + c];
              }
            }
            const std::size_t kc = k * n_vir + c;
            const double* g_bd = g_kc_bd.data() + kc * vv;
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bwr_ab.data(), g_bd, bt_ij, 1.0, 1.0,
                             plan);
            tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, bwr_ab.data(), t_ij, bg_bd.data(), 1.0,
                             0.0, plan);
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t d = 0; d < n_vir; ++d) {
                bar_g_vvov[(b * n_vir + d) * ov + kc] += bg_bd[b * n_vir + d];
              }
            }
          }
          for (std::size_t l = 0; l < n_occ; ++l) {
            const double* t_il = t2.data() + (i * n_occ + l) * vv;
            double* bt_il = out.bar_t2.data() + (i * n_occ + l) * vv;
            for (std::size_t c = 0; c < n_vir; ++c) {
              const std::size_t lj_kc = (l * n_occ + j) * ov + (k * n_vir + c);
              const double g_ljkc = g_ooov[lj_kc];
              double g_acc = 0.0;
              for (std::size_t ab = 0; ab < vv; ++ab) {
                const double bwv = bwr[ab * n_vir + c];
                bt_il[ab] -= bwv * g_ljkc;
                g_acc -= bwv * t_il[ab];
              }
              bar_g_ooov[lj_kc] += g_acc;
            }
          }
        }
      }
    }
  } else {
    const std::size_t v3 = 3 * n_vir;
    std::vector<double> g_bd(vv, 0.0), bwr_ab(vv, 0.0), bg_bd(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* t_ij = t2.data() + (i * n_occ + j) * vv;
        double* bt_ij = out.bar_t2.data() + (i * n_occ + j) * vv;
        for (std::size_t k = 0; k < n_occ; ++k) {
          std::size_t tid = 0;
          int slots[3] = {0, 1, 2};
          map_ordered_triple(i, j, k, tid, slots);
          const auto& tf = triple_fits[tid];
          auto& bg_vv = bar_g_vvov_t[tid];
          auto& bg_oo = bar_g_ooov_t[tid];
          const double* bwr = bar_w_raw.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t c = 0; c < n_vir; ++c) {
            const std::size_t sc = static_cast<std::size_t>(slots[2]) * n_vir + c;
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                bwr_ab[a * n_vir + b] = bwr[(a * n_vir + b) * n_vir + c];
              }
            }
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t d = 0; d < n_vir; ++d) {
                g_bd[b * n_vir + d] = tf.g_vvov_t[(b * n_vir + d) * v3 + sc];
              }
            }
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bwr_ab.data(), g_bd.data(), bt_ij, 1.0,
                             1.0, plan);
            tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, bwr_ab.data(), t_ij, bg_bd.data(), 1.0,
                             0.0, plan);
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t d = 0; d < n_vir; ++d) {
                bg_vv[(b * n_vir + d) * v3 + sc] += bg_bd[b * n_vir + d];
              }
            }
          }
          for (std::size_t l = 0; l < n_occ; ++l) {
            const double* t_il = t2.data() + (i * n_occ + l) * vv;
            double* bt_il = out.bar_t2.data() + (i * n_occ + l) * vv;
            const std::size_t lsj = l * 3 + static_cast<std::size_t>(slots[1]);
            for (std::size_t c = 0; c < n_vir; ++c) {
              const std::size_t sc = static_cast<std::size_t>(slots[2]) * n_vir + c;
              const double g_ljkc = tf.g_ooov_t[lsj * v3 + sc];
              double g_acc = 0.0;
              for (std::size_t ab = 0; ab < vv; ++ab) {
                const double bwv = bwr[ab * n_vir + c];
                bt_il[ab] -= bwv * g_ljkc;
                g_acc -= bwv * t_il[ab];
              }
              bg_oo[lsj * v3 + sc] += g_acc;
            }
          }
        }
      }
    }
  }

  // Step 3 pullback: Q_ijk = U_pair * W_tno * U_pair^T -> bar_w_eff & bar_d_pair (TNO Frechet)!
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const std::size_t ij = i * n_occ + j;
        const std::size_t ik = i * n_occ + k;
        const std::size_t jk = j * n_occ + k;

        // Symmetrize bar_q[ijk] since Q_ijk was symmetrized.
        std::vector<double> bq_sym(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bq_sym[a * n_vir + b] = 0.5 * (bar_q[ijk][a * n_vir + b] + bar_q[ijk][b * n_vir + a]);
          }
        }
        // bar_U_pair = bq_sym * U_pair * W_tno + W_tno * U_pair * bq_sym
        // (symmetric since bq_sym, U_pair, W_tno are symmetric).
        std::vector<double> u_wt(vv, 0.0), wt_u(vv, 0.0), bar_u_pair(vv, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, u_pair[ijk].data(), w_tno[ijk].data(),
                         u_wt.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_tno[ijk].data(), u_pair[ijk].data(),
                         wt_u.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bq_sym.data(), u_wt.data(),
                         bar_u_pair.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, wt_u.data(), bq_sym.data(),
                         bar_u_pair.data(), 1.0, 1.0, plan);
        for (std::size_t ab = 0; ab < vv; ++ab) {
          const double v = bar_u_pair[ab] / 3.0;
          out.bar_w_eff[ij * vv + ab] += v;
          out.bar_w_eff[ik * vv + ab] += v;
          out.bar_w_eff[jk * vv + ab] += v;
        }

        if (opts.enable_tno_filter &&
            !opts.spatial_cc_options.ccsd_options.omit_filter_response_for_test) {
          std::vector<double> tmp(vv, 0.0), bar_wtno(vv, 0.0);
          tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, u_pair[ijk].data(), bq_sym.data(),
                           tmp.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp.data(), u_pair[ijk].data(),
                           bar_wtno.data(), 1.0, 0.0, plan);
          const auto bar_dtno =
              frechet_filter_vjp(tno_eigs[ijk], bar_wtno, n_vir, opts.tno_lo, opts.tno_hi, plan);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            const double v = bar_dtno[ab] / 3.0;
            out.bar_d_pair[ij * vv + ab] += v;
            out.bar_d_pair[ik * vv + ab] += v;
            out.bar_d_pair[jk * vv + ab] += v;
          }
        }
      }
    }
  }

  // Step 2 pullback: bar_w_trip[ijk] -> bar_d_atom!
  if (opts.enable_triple_screening) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          const std::size_t ijk = (i * n_occ + j) * n_occ + k;
          const double bs = bar_w_trip[ijk] *
                            quintic_smoothstep_deriv(s_trip[ijk], opts.triple_lo, opts.triple_hi);
          if (bs == 0.0) continue;
          for (std::size_t atom = 0; atom < n_atoms; ++atom) {
            const double di = d_atom[i * n_atoms + atom];
            const double dj = d_atom[j * n_atoms + atom];
            const double dk = d_atom[k * n_atoms + atom];
            out.bar_d_atom[i * n_atoms + atom] += bs * dj * dk;
            out.bar_d_atom[j * n_atoms + atom] += bs * di * dk;
            out.bar_d_atom[k * n_atoms + atom] += bs * di * dj;
          }
        }
      }
    }
  }

  // Step 1 pullback: global DF -> bar_b_loc, OR triple-local DF ->
  // bar_j/bar_3c/bar_l/bar_cv/bar_d_atom!
  if (!use_trip_fit) {
    std::vector<double> bg_ovov_s(ov * ov, 0.0);
    for (std::size_t p = 0; p < ov; ++p) {
      for (std::size_t q = 0; q < ov; ++q) {
        bg_ovov_s[p * ov + q] = bar_g_ovov[p * ov + q] + bar_g_ovov[q * ov + p];
      }
    }
    std::vector<double> bar_b_oo(naux * oo, 0.0), bar_b_ov(naux * ov, 0.0),
        bar_b_vv(naux * vv, 0.0);
    tensor::cpu_gemm('N', 'N', naux, ov, ov, b_ov.data(), bg_ovov_s.data(), bar_b_ov.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', naux, vv, ov, b_ov.data(), bar_g_vvov.data(), bar_b_vv.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', naux, ov, vv, b_vv.data(), bar_g_vvov.data(), bar_b_ov.data(), 1.0,
                     1.0, plan);
    tensor::cpu_gemm('N', 'T', naux, oo, ov, b_ov.data(), bar_g_ooov.data(), bar_b_oo.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', naux, ov, oo, b_oo.data(), bar_g_ooov.data(), bar_b_ov.data(), 1.0,
                     1.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      double* bbp = out.bar_b_loc.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          bbp[i * n_mo + j] += bar_b_oo[(p * n_occ + i) * n_occ + j];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          bbp[i * n_mo + (n_occ + a)] += bar_b_ov[(p * n_occ + i) * n_vir + a];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          bbp[(n_occ + a) * n_mo + (n_occ + b)] += bar_b_vv[(p * n_vir + a) * n_vir + b];
        }
      }
    }
  } else {
    const std::size_t nbf = in.nbf;
    const std::size_t nbf_sq = nbf * nbf;
    const std::size_t v3 = 3 * n_vir;
    const std::size_t o3 = 3 * n_occ;
    out.bar_j_ao_extra.assign(naux * naux, 0.0);
    out.bar_3c_ao_extra.assign(nbf_sq * naux, 0.0);
    out.bar_l_occ_extra.assign(nbf * n_occ, 0.0);
    out.bar_c_vir_extra.assign(nbf * n_vir, 0.0);

    std::vector<double> bar_e_oo(naux * oo, 0.0), bar_e_ov(naux * ov, 0.0),
        bar_e_vv(naux * vv, 0.0);
    std::vector<double> bar_w_fit_i(n_occ * n_atoms, 0.0);
    std::vector<double> bar_p_global(retained_sub.truncated ? (naux * naux) : 0, 0.0);
    std::vector<double> bar_j_kept_global(retained_sub.truncated ? (naux * naux) : 0, 0.0);

    for (std::size_t tid = 0; tid < triple_fits.size(); ++tid) {
      const auto& tf = triple_fits[tid];
      const std::size_t m = tf.active_indices.size();
      if (m == 0) continue;

      const auto& bg_ov = bar_g_ovov_t[tid];
      const auto& bg_vv = bar_g_vvov_t[tid];
      const auto& bg_oo = bar_g_ooov_t[tid];

      // 1) bar_e_vv_t = k_eov_t * bg_vv^T, bar_e_oo_t = k_eov_t * bg_oo^T.
      std::vector<double> be_vv_t(m * vv, 0.0), be_oo_t(m * o3, 0.0);
      tensor::cpu_gemm('N', 'T', m, vv, v3, tf.k_eov_t.data(), bg_vv.data(), be_vv_t.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', m, o3, v3, tf.k_eov_t.data(), bg_oo.data(), be_oo_t.data(), 1.0,
                       0.0, plan);

      // 2) rhs_m_v3 = e_vv_t * bg_vv + e_oo_t * bg_oo + e_ov_t * bg_ov  (for bar_k_fit)
      //    bar_k_eov_tot = rhs_m_v3 + e_ov_t * bg_ov^T  (for bar_e_ov_t = k_fit * bar_k_eov_tot).
      std::vector<double> rhs_mv3(m * v3, 0.0);
      tensor::cpu_gemm('N', 'N', m, v3, vv, tf.e_vv_t.data(), bg_vv.data(), rhs_mv3.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', m, v3, o3, tf.e_oo_t.data(), bg_oo.data(), rhs_mv3.data(), 1.0,
                       1.0, plan);
      tensor::cpu_gemm('N', 'N', m, v3, v3, tf.e_ov_t.data(), bg_ov.data(), rhs_mv3.data(), 1.0,
                       1.0, plan);

      std::vector<double> bk_raw(m * m, 0.0);
      tensor::cpu_gemm('N', 'T', m, m, v3, rhs_mv3.data(), tf.e_ov_t.data(), bk_raw.data(), 1.0,
                       0.0, plan);

      std::vector<double> rhs_eov = rhs_mv3;
      tensor::cpu_gemm('N', 'T', m, v3, v3, tf.e_ov_t.data(), bg_ov.data(), rhs_eov.data(), 1.0,
                       1.0, plan);
      std::vector<double> be_ov_t(m * v3, 0.0);
      tensor::cpu_gemm('N', 'N', m, v3, m, tf.k_fit_act.data(), rhs_eov.data(), be_ov_t.data(), 1.0,
                       0.0, plan);

      // Scatter active auxiliaries back into global raw-MO adjoints.
      const std::size_t u_arr[3] = {tf.u0, tf.u1, tf.u2};
      for (std::size_t q = 0; q < m; ++q) {
        const std::size_t p = tf.active_indices[q];
        for (std::size_t ab = 0; ab < vv; ++ab) bar_e_vv[p * vv + ab] += be_vv_t[q * vv + ab];
        for (std::size_t s = 0; s < 3; ++s) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            bar_e_ov[(p * n_occ + u_arr[s]) * n_vir + a] += be_ov_t[q * v3 + s * n_vir + a];
          }
          for (std::size_t l = 0; l < n_occ; ++l) {
            bar_e_oo[(p * n_occ + l) * n_occ + u_arr[s]] += be_oo_t[q * o3 + (l * 3 + s)];
          }
        }
      }

      // 3) Pull back bk_sym through K_fit = W_act C_act W_act in O(m^3) active-domain work:
      //    bar_C = W_act bk_sym W_act, bar_B = -C_act bar_C C_act (where B = W_act J_AA W_act -
      //    gamma W_act^2), and for the projected subspace bar_G = (1/gamma)(I - B C_act) bar_C
      //    (I - C_act B) accumulated into shared global bar_P & bar_J_kept.
      std::vector<double> bk_sym(m * m, 0.0), bar_c(m * m, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t b = 0; b < m; ++b) {
          const double s = 0.5 * (bk_raw[a * m + b] + bk_raw[b * m + a]);
          bk_sym[a * m + b] = s;
          bar_c[a * m + b] = tf.w_act[a] * s * tf.w_act[b];
        }
      }
      std::vector<double> c_bc(m * m, 0.0), bar_b(m * m, 0.0);
      tensor::cpu_gemm('N', 'N', m, m, m, tf.c_act.data(), bar_c.data(), c_bc.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', m, m, m, c_bc.data(), tf.c_act.data(), bar_b.data(), -1.0, 0.0,
                       plan);
      if (!tf.used_projected_subspace) {
        for (std::size_t a = 0; a < m; ++a) {
          const std::size_t pa = tf.active_indices[a];
          for (std::size_t b = 0; b < m; ++b) {
            const std::size_t pb = tf.active_indices[b];
            out.bar_j_ao_extra[pa * naux + pb] += tf.w_act[a] * bar_b[a * m + b] * tf.w_act[b];
          }
        }
      } else {
        for (std::size_t a = 0; a < m; ++a) {
          const std::size_t pa = tf.active_indices[a];
          for (std::size_t b = 0; b < m; ++b) {
            const std::size_t pb = tf.active_indices[b];
            bar_j_kept_global[pa * naux + pb] += tf.w_act[a] * bar_b[a * m + b] * tf.w_act[b];
          }
        }
        const double inv_gamma = 1.0 / opts.triple_fit_gamma;
        if (tf.all_unit_weights) {
          // Exact all-unit endpoint: d(J_kept^+)/dP contribution is
          //   (I - P) bar_c J_kept^+ + J_kept^+ bar_c (I - P), independent of gamma!
          std::vector<double> i_minus_p(naux * naux, 0.0), tmp_p1(naux * naux, 0.0),
              tmp_p2(naux * naux, 0.0);
          for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
              i_minus_p[p * naux + q] = ((p == q) ? 1.0 : 0.0) - retained_sub.p_proj[p * naux + q];
            }
          }
          tensor::cpu_gemm('N', 'N', naux, naux, naux, tf.c_act.data(), bar_c.data(), tmp_p1.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', naux, naux, naux, tmp_p1.data(), i_minus_p.data(),
                           tmp_p2.data(), 1.0, 0.0, plan);
          for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
              bar_p_global[p * naux + q] += tmp_p2[p * naux + q] + tmp_p2[q * naux + p];
            }
          }
        } else if (std::isfinite(inv_gamma) &&
                   std::isfinite(opts.triple_fit_gamma * opts.triple_fit_gamma)) {
          // Well-scaled compact O(m^3) pullback: form E1 = I_m - (W J_AA W) C_act and
          // E2 = W^2 C_act separately so large gamma never cancels J_AA, then
          //   bar_G = (1/gamma) T_m bar_C T_m^T,  T_m = E1 + gamma E2.
          std::vector<double> wjw(m * m, 0.0), t_mat(m * m, 0.0), tmp_g(m * m, 0.0),
              bar_g(m * m, 0.0);
          for (std::size_t a = 0; a < m; ++a) {
            const std::size_t pa = tf.active_indices[a];
            for (std::size_t b = 0; b < m; ++b) {
              const std::size_t pb = tf.active_indices[b];
              const double jab =
                  0.5 * (retained_sub.j_kept[pa * naux + pb] + retained_sub.j_kept[pb * naux + pa]);
              wjw[a * m + b] = tf.w_act[a] * jab * tf.w_act[b];
            }
          }
          tensor::cpu_gemm('N', 'N', m, m, m, wjw.data(), tf.c_act.data(), t_mat.data(), -1.0, 0.0,
                           plan);
          for (std::size_t a = 0; a < m; ++a) {
            t_mat[a * m + a] += 1.0;
            const double gw2 = opts.triple_fit_gamma * tf.w_act[a] * tf.w_act[a];
            for (std::size_t b = 0; b < m; ++b) {
              t_mat[a * m + b] += gw2 * tf.c_act[a * m + b];
            }
          }
          tensor::cpu_gemm('N', 'N', m, m, m, t_mat.data(), bar_c.data(), tmp_g.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', m, m, m, tmp_g.data(), t_mat.data(), bar_g.data(), inv_gamma,
                           0.0, plan);
          for (std::size_t a = 0; a < m; ++a) {
            const std::size_t pa = tf.active_indices[a];
            for (std::size_t b = 0; b < m; ++b) {
              const std::size_t pb = tf.active_indices[b];
              bar_p_global[pa * naux + pb] += bar_g[a * m + b];
            }
          }
        } else {
          // Extreme subnormal/overflowing gamma fallback: direct retained-space projector pullback
          // bar_P += C bar_C_full (I - C A) + transpose without forming 1 / gamma or gamma^2.
          const std::size_t r = retained_sub.r_kept;
          std::vector<double> s_kept(naux * r, 0.0), w_full(naux, 0.0), a_full(naux * naux, 0.0);
          std::size_t col = 0;
          for (std::size_t k = 0; k < naux; ++k) {
            if (!retained_sub.is_kept[k]) continue;
            for (std::size_t p = 0; p < naux; ++p)
              s_kept[p * r + col] = in.j_eig->vectors[p * naux + k];
            ++col;
          }
          for (std::size_t a = 0; a < m; ++a) w_full[tf.active_indices[a]] = tf.w_act[a];
          for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
              a_full[p * naux + q] = w_full[p] * retained_sub.j_kept[p * naux + q] * w_full[q];
            }
            a_full[p * naux + p] += opts.triple_fit_gamma * (1.0 - w_full[p]) * (1.0 + w_full[p]);
          }
          std::vector<double> a_s(naux * r, 0.0), m_tilde(r * r, 0.0), x_mat(r * naux, 0.0);
          tensor::cpu_gemm('N', 'N', naux, r, naux, a_full.data(), s_kept.data(), a_s.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('T', 'N', r, r, naux, s_kept.data(), a_s.data(), m_tilde.data(), 1.0,
                           0.0, plan);
          for (std::size_t c = 0; c < r; ++c) {
            for (std::size_t p = 0; p < naux; ++p) x_mat[c * naux + p] = s_kept[p * r + c];
          }
          std::vector<double> chol = m_tilde;
          if (tensor::cpu_cholesky_lower(chol.data(), r, plan) == 0) {
            tensor::cpu_trsm('L', 'L', 'N', 'N', r, naux, chol.data(), x_mat.data(), 1.0, plan);
            tensor::cpu_trsm('L', 'L', 'T', 'N', r, naux, chol.data(), x_mat.data(), 1.0, plan);
          } else {
            const auto meig = tensor::cpu_symmetric_eigen(std::move(m_tilde), r, plan);
            const double me_max =
                std::max(opts.triple_fit_gamma, meig.values.empty() ? 0.0 : meig.values.back());
            const double cut = 1.0e-15 * me_max;
            std::vector<double> vs(r * r, 0.0), minv(r * r, 0.0);
            for (std::size_t row = 0; row < r; ++row) {
              for (std::size_t k = 0; k < r; ++k) {
                vs[row * r + k] = meig.vectors[row * r + k] *
                                  (meig.values[k] > cut ? (1.0 / meig.values[k]) : 0.0);
              }
            }
            tensor::cpu_gemm('N', 'T', r, r, r, vs.data(), meig.vectors.data(), minv.data(), 1.0,
                             0.0, plan);
            std::vector<double> x_rhs = x_mat;
            tensor::cpu_gemm('N', 'N', r, naux, r, minv.data(), x_rhs.data(), x_mat.data(), 1.0,
                             0.0, plan);
          }
          std::vector<double> c_full(naux * naux, 0.0), bc_full(naux * naux, 0.0),
              i_minus_ca(naux * naux, 0.0), tmp_p1(naux * naux, 0.0), tmp_p2(naux * naux, 0.0);
          tensor::cpu_gemm('N', 'N', naux, naux, r, s_kept.data(), x_mat.data(), c_full.data(), 1.0,
                           0.0, plan);
          for (std::size_t a = 0; a < m; ++a) {
            const std::size_t pa = tf.active_indices[a];
            for (std::size_t b = 0; b < m; ++b) {
              bc_full[pa * naux + tf.active_indices[b]] = bar_c[a * m + b];
            }
          }
          tensor::cpu_gemm('N', 'N', naux, naux, naux, c_full.data(), a_full.data(),
                           i_minus_ca.data(), -1.0, 0.0, plan);
          for (std::size_t p = 0; p < naux; ++p) i_minus_ca[p * naux + p] += 1.0;
          tensor::cpu_gemm('N', 'N', naux, naux, naux, c_full.data(), bc_full.data(), tmp_p1.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', naux, naux, naux, tmp_p1.data(), i_minus_ca.data(),
                           tmp_p2.data(), 1.0, 0.0, plan);
          for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
              bar_p_global[p * naux + q] += tmp_p2[p * naux + q] + tmp_p2[q * naux + p];
            }
          }
        }
      }
      if (!tf.all_unit_weights) {
        for (std::size_t a = 0; a < m; ++a) {
          const std::size_t pa = tf.active_indices[a];
          double outer_w = 0.0, inner_w = 0.0;
          for (std::size_t b = 0; b < m; ++b) {
            const std::size_t pb = tf.active_indices[b];
            const double jab =
                tf.used_projected_subspace
                    ? 0.5 * (retained_sub.j_kept[pa * naux + pb] +
                             retained_sub.j_kept[pb * naux + pa])
                    : 0.5 * ((*in.j_ao)[pa * naux + pb] + (*in.j_ao)[pb * naux + pa]);
            outer_w += bk_sym[a * m + b] * tf.c_act[a * m + b] * tf.w_act[b];
            inner_w += bar_b[a * m + b] * jab * tf.w_act[b];
          }
          const double bw_p = 2.0 * outer_w + 2.0 * inner_w -
                              2.0 * opts.triple_fit_gamma * tf.w_act[a] * bar_b[a * m + a];
          const std::size_t atom = static_cast<std::size_t>((*in.aux_atoms)[pa]);
          const double wi = w_fit_i[tf.u0 * n_atoms + atom];
          const double wj = w_fit_i[tf.u1 * n_atoms + atom];
          const double wk = w_fit_i[tf.u2 * n_atoms + atom];
          bar_w_fit_i[tf.u0 * n_atoms + atom] += bw_p * (1.0 - wj) * (1.0 - wk);
          bar_w_fit_i[tf.u1 * n_atoms + atom] += bw_p * (1.0 - wi) * (1.0 - wk);
          bar_w_fit_i[tf.u2 * n_atoms + atom] += bw_p * (1.0 - wi) * (1.0 - wj);
        }
      }
    }

    if (retained_sub.truncated) {
      // Single global pullback of accumulated (bar_P, bar_J_kept) -> bar_J_ao!
      std::vector<double> tmp1(naux * naux, 0.0), tmp2(naux * naux, 0.0);
      tensor::cpu_gemm('N', 'N', naux, naux, naux, retained_sub.p_proj.data(),
                       bar_j_kept_global.data(), tmp1.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', naux, naux, naux, tmp1.data(), retained_sub.p_proj.data(),
                       out.bar_j_ao_extra.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', naux, naux, naux, bar_j_kept_global.data(),
                       retained_sub.j_kept.data(), tmp2.data(), 1.0, 0.0, plan);
      std::vector<double> bar_p_tot(naux * naux, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        for (std::size_t q = 0; q < naux; ++q) {
          bar_p_tot[p * naux + q] =
              bar_p_global[p * naux + q] + tmp2[p * naux + q] + tmp2[q * naux + p];
        }
      }
      tensor::cpu_gemm('T', 'N', naux, naux, naux, in.j_eig->vectors.data(), bar_p_tot.data(),
                       tmp1.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', naux, naux, naux, tmp1.data(), in.j_eig->vectors.data(),
                       tmp2.data(), 1.0, 0.0, plan);
      for (std::size_t p = 0; p < naux; ++p) {
        const double lp = in.j_eig->values[p];
        const bool kp = retained_sub.is_kept[p];
        for (std::size_t q = 0; q < naux; ++q) {
          const double lq = in.j_eig->values[q];
          const bool kq = retained_sub.is_kept[q];
          if (kp && !kq) {
            tmp2[p * naux + q] /= (lp - lq);
          } else if (!kp && kq) {
            tmp2[p * naux + q] /= (lq - lp);
          } else {
            tmp2[p * naux + q] = 0.0;
          }
        }
      }
      tensor::cpu_gemm('N', 'N', naux, naux, naux, in.j_eig->vectors.data(), tmp2.data(),
                       tmp1.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', naux, naux, naux, tmp1.data(), in.j_eig->vectors.data(),
                       out.bar_j_ao_extra.data(), 1.0, 1.0, plan);
    }

    // Pull back bar_w_fit_i -> out.bar_d_atom.
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        out.bar_d_atom[i * n_atoms + atom] +=
            bar_w_fit_i[i * n_atoms + atom] * quintic_smoothstep_deriv(d_atom[i * n_atoms + atom],
                                                                       opts.triple_fit_lo,
                                                                       opts.triple_fit_hi);
      }
    }

    // Pull back raw MO 3-center adjoints (bar_e_oo, bar_e_ov, bar_e_vv) ->
    // (out.bar_3c_ao_extra, out.bar_l_occ_extra, out.bar_c_vir_extra).
    std::vector<double> ao_slice(nbf_sq, 0.0), half_o(nbf * n_occ, 0.0), half_v(nbf * n_vir, 0.0);
    std::vector<double> tmp_lo(nbf * n_occ, 0.0), tmp_lv(nbf * n_vir, 0.0), bar_ao(nbf_sq, 0.0);
    std::vector<double> boo_sym(oo, 0.0), bvv_sym(vv, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = (*in.three_center_ao)[(mu * nbf + nu) * naux + p];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ao_slice.data(), in.l_occ->data(), half_o.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, ao_slice.data(), in.c_vir->data(), half_v.data(),
                       1.0, 0.0, plan);

      const double* beoo = bar_e_oo.data() + p * oo;
      const double* beov = bar_e_ov.data() + p * ov;
      const double* bevv = bar_e_vv.data() + p * vv;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          boo_sym[i * n_occ + j] = beoo[i * n_occ + j] + beoo[j * n_occ + i];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          bvv_sym[a * n_vir + b] = bevv[a * n_vir + b] + bevv[b * n_vir + a];
        }
      }

      tensor::cpu_gemm('N', 'N', nbf, n_occ, n_occ, half_o.data(), boo_sym.data(),
                       out.bar_l_occ_extra.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, n_occ, n_vir, half_v.data(), beov, out.bar_l_occ_extra.data(),
                       1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, n_occ, half_o.data(), beov, out.bar_c_vir_extra.data(),
                       1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, n_vir, half_v.data(), bvv_sym.data(),
                       out.bar_c_vir_extra.data(), 1.0, 1.0, plan);

      std::fill(bar_ao.begin(), bar_ao.end(), 0.0);
      tensor::cpu_gemm('N', 'N', nbf, n_occ, n_occ, in.l_occ->data(), beoo, tmp_lo.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, tmp_lo.data(), in.l_occ->data(), bar_ao.data(),
                       1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, n_occ, in.l_occ->data(), beov, tmp_lv.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, tmp_lv.data(), in.c_vir->data(), bar_ao.data(),
                       1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, n_vir, in.c_vir->data(), bevv, tmp_lv.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, tmp_lv.data(), in.c_vir->data(), bar_ao.data(),
                       1.0, 1.0, plan);
      for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
        out.bar_3c_ao_extra[mn * naux + p] += bar_ao[mn];
      }
    }
  }

  return out;
}

}  // namespace

SmoothLocalTriplesResult compute_smooth_local_triples_cpu(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothLocalTriplesOptions& options) {
  return detail::compute_smooth_local_triples_with_tplus_hook(obs_system, df_aux_system, options,
                                                              nullptr);
}

namespace detail {

SmoothTriplesHookOutput evaluate_smooth_local_triples_stage(const SmoothTriplesHookInput& in,
                                                            const SmoothLocalTriplesOptions& opts,
                                                            bool need_adjoints) {
  if (in.host_memory_budget_bytes > 0 && in.n_occ > 0 && in.n_vir > 0) {
    auto checked_mul = [](std::size_t a, std::size_t b) -> std::size_t {
      if (a == 0 || b == 0) return 0;
      if (a > std::numeric_limits<std::size_t>::max() / b) {
        return std::numeric_limits<std::size_t>::max();
      }
      return a * b;
    };
    const std::size_t ooo = checked_mul(checked_mul(in.n_occ, in.n_occ), in.n_occ);
    const std::size_t vvv = checked_mul(checked_mul(in.n_vir, in.n_vir), in.n_vir);
    const std::size_t tensor_bytes = checked_mul(checked_mul(ooo, vvv), sizeof(double));
    // evaluate_local_triples holds w_raw, w_full, v_full, w_bar, v_bar, denom, and t3 (7 O^3V^3
    // tensors for T0 energy; +2 coupling/residual tensors for LocalT1; +3 adjoint tensors for
    // forces).
    const std::size_t base_mult = (opts.model == SmoothTriplesModel::LocalT1) ? 9U : 7U;
    const std::size_t mult = base_mult + (need_adjoints ? 3U : 0U);
    const std::size_t req_bytes = checked_mul(mult, tensor_bytes);
    if (req_bytes > in.host_memory_budget_bytes) {
      throw generativeqc::Error(
          GENERATIVEQC_STATUS_OUT_OF_MEMORY,
          "SmoothLocalTriples host memory budget exceeded before O(O^3 V^3) allocation: required " +
              std::to_string(req_bytes) + " bytes > budget " +
              std::to_string(in.host_memory_budget_bytes) + " bytes");
    }
  }
  return evaluate_local_triples(in, opts, need_adjoints);
}

SmoothLocalTriplesResult compute_smooth_local_triples_with_tplus_hook(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothLocalTriplesOptions& options, const SmoothFocalTPlusHookFn* tplus_hook) {
  if (options.model == SmoothTriplesModel::LocalT1) {
    if (!std::isfinite(options.t1_tolerance) || options.t1_tolerance <= 0.0) {
      throw std::invalid_argument(
          "SmoothLocalTriples requires positive finite t1_tolerance for LocalT1");
    }
    if (options.t1_max_iterations == 0) {
      throw std::invalid_argument("SmoothLocalTriples requires t1_max_iterations >= 1 for LocalT1");
    }
  }
  if (options.enable_tno_filter &&
      (!std::isfinite(options.tno_lo) || !std::isfinite(options.tno_hi) ||
       options.tno_hi <= options.tno_lo)) {
    throw std::invalid_argument("SmoothLocalTriples requires finite tno_lo < tno_hi");
  }
  if (options.enable_triple_screening &&
      (!std::isfinite(options.triple_lo) || !std::isfinite(options.triple_hi) ||
       options.triple_hi <= options.triple_lo)) {
    throw std::invalid_argument("SmoothLocalTriples requires finite triple_lo < triple_hi");
  }

  if (options.enable_triple_local_fitting &&
      (!std::isfinite(options.triple_fit_lo) || !std::isfinite(options.triple_fit_hi) ||
       options.triple_fit_hi <= options.triple_fit_lo || !std::isfinite(options.triple_fit_gamma) ||
       options.triple_fit_gamma <= 0.0)) {
    throw std::invalid_argument(
        "SmoothLocalTriples requires finite triple_fit_lo < triple_fit_hi and triple_fit_gamma > "
        "0");
  }

  SmoothSpatialDlpnoOptions sp_opts = options.spatial_cc_options;
  sp_opts.include_ccsd = true;

  SmoothTriplesHookFn hook = [&options](const SmoothTriplesHookInput& hin, bool need_adjoints) {
    return evaluate_local_triples(hin, options, need_adjoints);
  };

  SmoothTriplesHookOutput t_summary{};
  std::vector<double> triples_forces;
  const bool run_triples = (options.model != SmoothTriplesModel::None);
  const auto base = compute_smooth_spatial_dlpno_with_triples_hook(
      obs_system, df_aux_system, sp_opts, run_triples ? &hook : nullptr,
      run_triples ? &t_summary : nullptr,
      (run_triples && sp_opts.ccsd_options.compute_forces) ? &triples_forces : nullptr,
      run_triples ? tplus_hook : nullptr);

  SmoothLocalTriplesResult res{};
  res.hf_energy = base.hf_energy;
  res.mp2_corr_energy = base.mp2_corr_energy;
  res.local_cc_increment_energy = base.local_cc_increment_energy;
  res.ccsd_corr_energy = base.corr_energy;
  res.triples_energy = t_summary.triples_energy;
  res.total_corr_energy = res.ccsd_corr_energy + res.triples_energy;
  res.total_energy = res.hf_energy + res.total_corr_energy;

  res.model = options.model;
  res.n_occ = base.n_occ;
  res.n_frozen_core = base.n_frozen_core;
  res.n_active_occ = base.n_active_occ;
  res.n_vir = base.n_vir;
  res.n_aux = base.n_aux;
  res.orbital_mp2_energies = base.orbital_mp2_energies;
  res.orbital_triples_energies = t_summary.orbital_triples_energies;
  res.localization_rotation = base.localization_rotation;
  res.canonical_mo_coeffs = base.canonical_mo_coeffs;
  res.canonical_mo_energies = base.canonical_mo_energies;
  res.obs_overlap = base.obs_overlap;
  res.scf_density = base.scf_density;
  res.ccsd_iterations = base.ccsd_iterations;
  res.lambda_iterations = base.lambda_iterations;
  res.triples_iterations = t_summary.triples_iterations;
  res.triples_lambda_iterations = t_summary.triples_lambda_iterations;
  res.active_triple_count = t_summary.active_triple_count;
  res.hard_triple_count = t_summary.hard_triple_count;
  res.hard_tno_rank_sum = t_summary.hard_tno_rank_sum;
  res.partial_tno_count = t_summary.partial_tno_count;
  res.cpl_residual_norm = base.cpl_residual_norm;
  res.contraction_work = base.contraction_work;

  if (sp_opts.ccsd_options.compute_forces) {
    const std::size_t ncoord = base.total_forces.size();
    res.hf_forces = base.hf_forces;
    res.mp2_forces = base.mp2_forces;
    res.cc_increment_forces = base.cc_increment_forces;
    res.triples_forces = run_triples ? std::move(triples_forces) : std::vector<double>(ncoord, 0.0);
    res.total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      res.total_forces[c] = base.total_forces[c] + res.triples_forces[c];
    }
  }
  return res;
}

}  // namespace detail

}  // namespace generativeqc::local_cc
