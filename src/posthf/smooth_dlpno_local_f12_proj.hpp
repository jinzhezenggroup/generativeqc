#pragma once

/**
 * Exact C^2-smooth, basis-invariant, O(1)-rank pair-local RI subspace projectors
 * (M_occ, M_vir, M_cabs) for Pair-Local MP2-F12/3C(FIX) and Local CCSD-F12b (#3621 §4).
 *
 * Each projector has the strictly positive-semidefinite form
 *   M = P_fix + P_perp (U_act^T diag(w_act) U_act) P_perp = Q diag(lam) Q^T
 * where U = S^{1/2} C (U^T U = I), active_ao = {mu : w_ao[mu] > 0} has O(1) size d,
 * Q [n_orb, r] has orthonormal columns (r <= |fixed| + d = O(1)), and lam in (0, 1].
 *
 * Every contraction in 3C(FIX) MP2-F12 / offdiag-FX / V-tile is evaluated in the O(1)
 * orthonormal basis Q (using existing compiler-emitted AOT kernels with zero change),
 * reducing pair work from O(N^3) to O(1) per active pair (O(N) total). Both forward
 * and reverse-mode VJPs are exact to machine precision with zero 1/sqrt(w) singularities
 * and zero differentiation of Q.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc::f12_proj_detail {

struct SmoothProjectorOp {
  bool use_global{true};
  bool has_ao_factor{false};               // true when !use_global && d > 0 && d < n_orb
  std::size_t n_orb{0};
  std::size_t r{0};
  std::vector<std::size_t> fixed_indices;  // 0..2 fixed basis vectors (weight 1)
  std::vector<std::size_t> active_ao;      // [d] AOs with w_ao[mu] > 0
  std::vector<double> w_act;               // [d]
  std::vector<double> u_act;               // [d, n_orb] rows of S^{1/2} C (zeroed on fixed_indices)
  std::vector<double> q_basis;             // [n_orb, r] orthonormal columns
  std::vector<double> lam;                 // [r] eigenvalues in [0, 1]
  std::vector<double> u_q;                 // [d, r] = u_act * q_basis
  std::vector<double> t_ao;                // [d, r]: Q = U_raw[active_ao,:]^T * t_ao + E_fix * t_fix
  std::vector<double> t_fix;               // [n_fix, r]
  std::vector<double> g0_ao;               // [d, d] = u_act * u_act^T
  double effective_rank{0.0};
};

inline SmoothProjectorOp build_smooth_projector_op(
    const std::vector<double>& u_full, std::size_t n_ao, std::size_t n_orb,
    const std::vector<double>& w_ao, const std::vector<std::size_t>& fixed_indices,
    bool enable_local, const tensor::CpuLinalgPlan& plan,
    const std::vector<double>* p_ao_opt = nullptr) {
  SmoothProjectorOp op{};
  op.n_orb = n_orb;
  op.fixed_indices = fixed_indices;
  bool all_unit = !enable_local || (n_orb == 0);
  if (!all_unit) {
    all_unit = true;
    op.active_ao.reserve(n_ao);
    op.w_act.reserve(n_ao);
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      const double wm = w_ao[mu];
      if (wm > 0.0) {
        op.active_ao.push_back(mu);
        op.w_act.push_back(wm);
      }
      if (std::abs(wm - 1.0) > 1.0e-15) all_unit = false;
    }
  }
  op.use_global = all_unit;
  if (all_unit) {
    op.active_ao.clear();
    op.w_act.clear();
    op.r = n_orb;
    op.effective_rank = static_cast<double>(n_orb);
    return op;
  }

  const std::size_t d = op.active_ao.size();
  const std::size_t n_fix = fixed_indices.size();
  op.u_act.assign(d * n_orb, 0.0);
  double tr = static_cast<double>(n_fix);
  const bool use_p_ao = (p_ao_opt != nullptr && p_ao_opt->size() == n_ao * n_ao);
  for (std::size_t u = 0; u < d; ++u) {
    const std::size_t mu = op.active_ao[u];
    const double* src = u_full.data() + mu * n_orb;
    double* ua = op.u_act.data() + u * n_orb;
    std::copy_n(src, n_orb, ua);
    for (std::size_t fx : fixed_indices) ua[fx] = 0.0;
    if (!use_p_ao) {
      const double wm = op.w_act[u];
      for (std::size_t k = 0; k < n_orb; ++k) tr += wm * ua[k] * ua[k];
    }
  }

  std::vector<double> q_perp;
  std::vector<double> lam_perp;
  std::vector<double> t_perp;
  std::vector<double> u_q_perp;
  bool built_ao_factor = false;
  const std::size_t max_perp = (n_orb > n_fix) ? (n_orb - n_fix) : 0;
  if (d > 0 && max_perp > 0) {
    if (d >= n_orb) {
      // Form the smaller n_orb x n_orb operator M_perp = A^T A directly: avoids 1/sqrt(lam)
      // scaling, guarantees strictly rp <= n_orb - n_fix, and yields orthonormal q_perp directly.
      std::vector<double> a_mat(d * n_orb, 0.0);
      for (std::size_t u = 0; u < d; ++u) {
        const double sw = std::sqrt(op.w_act[u]);
        const double* ua = op.u_act.data() + u * n_orb;
        double* am = a_mat.data() + u * n_orb;
        for (std::size_t k = 0; k < n_orb; ++k) am[k] = sw * ua[k];
      }
      if (use_p_ao) {
        for (std::size_t u = 0; u < d; ++u) {
          const std::size_t mu = op.active_ao[u];
          double diag_g = (*p_ao_opt)[mu * n_ao + mu];
          for (std::size_t fx : fixed_indices) {
            const double uf = u_full[mu * n_orb + fx];
            diag_g -= uf * uf;
          }
          tr += op.w_act[u] * diag_g;
        }
      }
      std::vector<double> m_perp(n_orb * n_orb, 0.0);
      tensor::cpu_gemm('T', 'N', n_orb, n_orb, d, a_mat.data(), a_mat.data(), m_perp.data(), 1.0,
                       0.0, plan);
      for (std::size_t i = 0; i < n_orb; ++i) {
        for (std::size_t j = i + 1; j < n_orb; ++j) {
          const double s = 0.5 * (m_perp[i * n_orb + j] + m_perp[j * n_orb + i]);
          m_perp[i * n_orb + j] = s;
          m_perp[j * n_orb + i] = s;
        }
      }
      const auto eig = tensor::cpu_symmetric_eigen(std::move(m_perp), n_orb, plan);
      const double max_ev = eig.values.empty() ? 0.0 : eig.values.back();
      const double ev_cut = 1.0e-15 * std::max(1.0, max_ev);
      std::vector<std::size_t> kept;
      for (std::size_t k = 0; k < n_orb; ++k) {
        if (eig.values[k] > ev_cut) kept.push_back(k);
      }
      if (kept.size() > max_perp) {
        kept.erase(kept.begin(),
                   kept.begin() + static_cast<std::ptrdiff_t>(kept.size() - max_perp));
      }
      const std::size_t rp = kept.size();
      if (rp > 0) {
        lam_perp.resize(rp);
        q_perp.assign(n_orb * rp, 0.0);
        for (std::size_t c = 0; c < rp; ++c) {
          const std::size_t idx = kept[c];
          lam_perp[c] = eig.values[idx];
          for (std::size_t row = 0; row < n_orb; ++row) {
            q_perp[row * rp + c] = eig.vectors[row * n_orb + idx];
          }
        }
        for (std::size_t fx : fixed_indices) {
          std::fill_n(q_perp.data() + fx * rp, rp, 0.0);
        }
      }
    } else {
      // O(d^3) AO-factorized path: build G0 = u_act * u_act^T from precomputed P_ao, eigendecompose
      // gram = diag(sqrt(w)) * G0 * diag(sqrt(w)), and perform two-pass MGS in d-space so Q_perp =
      // u_act^T * t_perp with exact O(1) AO factorization (t_ao, t_fix).
      std::vector<double> g0(d * d, 0.0);
      if (use_p_ao) {
        for (std::size_t u = 0; u < d; ++u) {
          const std::size_t mu = op.active_ao[u];
          for (std::size_t v = u; v < d; ++v) {
            const std::size_t nu = op.active_ao[v];
            double s = (*p_ao_opt)[mu * n_ao + nu];
            for (std::size_t fx : fixed_indices) {
              s -= u_full[mu * n_orb + fx] * u_full[nu * n_orb + fx];
            }
            g0[u * d + v] = s;
            g0[v * d + u] = s;
          }
          tr += op.w_act[u] * g0[u * d + u];
        }
      } else {
        tensor::cpu_gemm('N', 'T', d, d, n_orb, op.u_act.data(), op.u_act.data(), g0.data(), 1.0,
                         0.0, plan);
        for (std::size_t u = 0; u < d; ++u) {
          for (std::size_t v = u + 1; v < d; ++v) {
            const double s = 0.5 * (g0[u * d + v] + g0[v * d + u]);
            g0[u * d + v] = s;
            g0[v * d + u] = s;
          }
        }
      }
      std::vector<double> sw(d, 0.0);
      for (std::size_t u = 0; u < d; ++u) sw[u] = std::sqrt(op.w_act[u]);
      std::vector<double> gram(d * d, 0.0);
      for (std::size_t u = 0; u < d; ++u) {
        for (std::size_t v = u; v < d; ++v) {
          const double val = sw[u] * sw[v] * g0[u * d + v];
          gram[u * d + v] = val;
          gram[v * d + u] = val;
        }
      }
      const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), d, plan);
      const double max_ev = eig.values.empty() ? 0.0 : eig.values.back();
      const double ev_cut = 1.0e-15 * std::max(1.0, max_ev);
      std::vector<std::size_t> kept;
      for (std::size_t k = 0; k < d; ++k) {
        if (eig.values[k] > ev_cut) kept.push_back(k);
      }
      if (kept.size() > max_perp) {
        kept.erase(kept.begin(),
                   kept.begin() + static_cast<std::ptrdiff_t>(kept.size() - max_perp));
      }
      const std::size_t rp = kept.size();
      op.g0_ao = std::move(g0);
      built_ao_factor = true;
      if (rp > 0) {
        t_perp.assign(d * rp, 0.0);
        u_q_perp.assign(d * rp, 0.0);
        lam_perp.resize(rp);
        for (std::size_t c = 0; c < rp; ++c) {
          const std::size_t idx = kept[c];
          lam_perp[c] = eig.values[idx];
          const double inv_s = 1.0 / std::sqrt(eig.values[idx]);
          for (std::size_t u = 0; u < d; ++u) {
            t_perp[u * rp + c] = sw[u] * eig.vectors[u * d + idx] * inv_s;
          }
        }
        // Two-pass MGS in d-space under exact inner product <q_a, q_b> = t_a^T * G0 * t_b.
        std::vector<std::size_t> valid_cols;
        valid_cols.reserve(rp);
        std::vector<double> gt(d, 0.0);
        for (std::size_t c = 0; c < rp; ++c) {
          for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t u = 0; u < d; ++u) {
              double s = 0.0;
              const double* grow = op.g0_ao.data() + u * d;
              for (std::size_t v = 0; v < d; ++v) s += grow[v] * t_perp[v * rp + c];
              gt[u] = s;
            }
            for (std::size_t p : valid_cols) {
              double dot = 0.0;
              for (std::size_t u = 0; u < d; ++u) dot += t_perp[u * rp + p] * gt[u];
              for (std::size_t u = 0; u < d; ++u) t_perp[u * rp + c] -= dot * t_perp[u * rp + p];
            }
          }
          double n2 = 0.0;
          for (std::size_t u = 0; u < d; ++u) {
            double s = 0.0;
            const double* grow = op.g0_ao.data() + u * d;
            for (std::size_t v = 0; v < d; ++v) s += grow[v] * t_perp[v * rp + c];
            gt[u] = s;
            n2 += t_perp[u * rp + c] * s;
          }
          if (n2 > 1.0e-12) {
            const double inv_n = 1.0 / std::sqrt(n2);
            for (std::size_t u = 0; u < d; ++u) {
              t_perp[u * rp + c] *= inv_n;
              u_q_perp[u * rp + c] = gt[u] * inv_n;
            }
            valid_cols.push_back(c);
          }
        }
        if (valid_cols.size() < rp) {
          const std::size_t rp_new = valid_cols.size();
          std::vector<double> t_comp(d * rp_new, 0.0);
          std::vector<double> uq_comp(d * rp_new, 0.0);
          std::vector<double> lam_comp(rp_new, 0.0);
          for (std::size_t nc = 0; nc < rp_new; ++nc) {
            const std::size_t oc = valid_cols[nc];
            lam_comp[nc] = lam_perp[oc];
            for (std::size_t u = 0; u < d; ++u) {
              t_comp[u * rp_new + nc] = t_perp[u * rp + oc];
              uq_comp[u * rp_new + nc] = u_q_perp[u * rp + oc];
            }
          }
          t_perp = std::move(t_comp);
          u_q_perp = std::move(uq_comp);
          lam_perp = std::move(lam_comp);
        }
        const std::size_t rp_fin = lam_perp.size();
        if (rp_fin > 0) {
          q_perp.assign(n_orb * rp_fin, 0.0);
          tensor::cpu_gemm('T', 'N', n_orb, rp_fin, d, op.u_act.data(), t_perp.data(),
                           q_perp.data(), 1.0, 0.0, plan);
          for (std::size_t fx : fixed_indices) {
            std::fill_n(q_perp.data() + fx * rp_fin, rp_fin, 0.0);
          }
        }
      }
    }
  } else if (use_p_ao) {
    for (std::size_t u = 0; u < d; ++u) {
      const std::size_t mu = op.active_ao[u];
      double diag_g = (*p_ao_opt)[mu * n_ao + mu];
      for (std::size_t fx : fixed_indices) {
        const double uf = u_full[mu * n_orb + fx];
        diag_g -= uf * uf;
      }
      tr += op.w_act[u] * diag_g;
    }
  }
  op.effective_rank = tr;

  const std::size_t rp = lam_perp.size();
  const std::size_t r_tot = n_fix + rp;
  if (r_tot == 0) {
    // Non-empty 1-col zero-eigenvalue basis so AOT kernels always get positive dimension >= 1.
    op.r = 1;
    op.q_basis.assign(n_orb, 0.0);
    if (n_orb > 0) op.q_basis[0] = 1.0;
    op.lam.assign(1, 0.0);
    op.u_q.assign(d, 0.0);
    return op;
  }
  op.r = r_tot;
  op.q_basis.assign(n_orb * r_tot, 0.0);
  op.lam.assign(r_tot, 0.0);
  for (std::size_t f = 0; f < n_fix; ++f) {
    op.q_basis[fixed_indices[f] * r_tot + f] = 1.0;
    op.lam[f] = 1.0;
  }
  for (std::size_t c = 0; c < rp; ++c) {
    op.lam[n_fix + c] = lam_perp[c];
    for (std::size_t row = 0; row < n_orb; ++row) {
      op.q_basis[row * r_tot + (n_fix + c)] = q_perp[row * rp + c];
    }
  }
  op.u_q.assign(d * r_tot, 0.0);
  if (built_ao_factor) {
    op.has_ao_factor = true;
    op.t_ao.assign(d * r_tot, 0.0);
    op.t_fix.assign(n_fix * r_tot, 0.0);
    for (std::size_t f = 0; f < n_fix; ++f) op.t_fix[f * r_tot + f] = 1.0;
    for (std::size_t c = 0; c < rp; ++c) {
      for (std::size_t u = 0; u < d; ++u) {
        op.t_ao[u * r_tot + (n_fix + c)] = t_perp[u * rp + c];
        op.u_q[u * r_tot + (n_fix + c)] = u_q_perp[u * rp + c];
      }
      for (std::size_t f = 0; f < n_fix; ++f) {
        const std::size_t fx = fixed_indices[f];
        double dot = 0.0;
        for (std::size_t u = 0; u < d; ++u) {
          dot += u_full[op.active_ao[u] * n_orb + fx] * t_perp[u * rp + c];
        }
        op.t_fix[f * r_tot + (n_fix + c)] = -dot;
      }
    }
  } else if (d > 0) {
    tensor::cpu_gemm('N', 'N', d, r_tot, n_orb, op.u_act.data(), op.q_basis.data(), op.u_q.data(),
                     1.0, 0.0, plan);
  }
  return op;
}

struct SmoothRiPairProj {
  bool active{false};
  SmoothProjectorOp occ;
  SmoothProjectorOp vir;
  SmoothProjectorOp cabs;
  std::size_t local_i{0};
  std::size_t local_j{0};

  std::size_t r_occ() const noexcept { return occ.r; }
  std::size_t r_vir() const noexcept { return vir.r; }
  std::size_t r_cabs() const noexcept { return cabs.r; }
  std::size_t r_obs() const noexcept { return occ.r + vir.r; }
  std::size_t r_ri() const noexcept { return occ.r + vir.r + cabs.r; }
};

struct SmoothRiPairAdj {
  std::vector<double> u_bar_occ;   // [d_o, n_occ]
  std::vector<double> u_bar_vir;   // [d_v, n_vir]
  std::vector<double> u_bar_cabs;  // [d_c, n_cabs]
  std::vector<double> bar_w_occ;   // [d_o] direct AO-factorized bar_w contributions
  std::vector<double> bar_w_vir;   // [d_v]
  std::vector<double> bar_w_cabs;  // [d_c]

  explicit SmoothRiPairAdj(const SmoothRiPairProj& p)
      : u_bar_occ(p.occ.active_ao.size() * p.occ.n_orb, 0.0),
        u_bar_vir(p.vir.active_ao.size() * p.vir.n_orb, 0.0),
        u_bar_cabs(p.cabs.active_ao.size() * p.cabs.n_orb, 0.0),
        bar_w_occ(p.occ.active_ao.size(), 0.0),
        bar_w_vir(p.vir.active_ao.size(), 0.0),
        bar_w_cabs(p.cabs.active_ao.size(), 0.0) {}
};

inline std::vector<double> project_slice_right_block(const double* src, std::size_t m,
                                                     std::size_t src_ld, std::size_t col_off,
                                                     const SmoothProjectorOp& op,
                                                     const tensor::CpuLinalgPlan& plan,
                                                     std::size_t& work_acc) {
  const std::size_t n = op.n_orb;
  const std::size_t r = op.r;
  std::vector<double> blk(m * n, 0.0);
  for (std::size_t p = 0; p < m; ++p) {
    std::copy_n(src + p * src_ld + col_off, n, blk.data() + p * n);
  }
  if (op.use_global || m == 0 || r == 0) return blk;
  std::vector<double> out(m * r, 0.0);
  tensor::cpu_gemm('N', 'N', m, r, n, blk.data(), op.q_basis.data(), out.data(), 1.0, 0.0, plan);
  work_acc += 2 * m * r * n;
  for (std::size_t p = 0; p < m; ++p) {
    double* row = out.data() + p * r;
    for (std::size_t k = 0; k < r; ++k) row[k] *= op.lam[k];
  }
  return out;
}

inline std::vector<double> project_slice_right_ri(const std::vector<double>& src, std::size_t m,
                                                  const SmoothRiPairProj& proj,
                                                  const tensor::CpuLinalgPlan& plan,
                                                  std::size_t& work_acc) {
  const std::size_t no = proj.occ.n_orb;
  const std::size_t nv = proj.vir.n_orb;
  const std::size_t nc = proj.cabs.n_orb;
  const std::size_t n_ri = no + nv + nc;
  const std::size_t ro = proj.r_occ();
  const std::size_t rv = proj.r_vir();
  const std::size_t rc = proj.r_cabs();
  const std::size_t r_ri = ro + rv + rc;
  std::vector<double> dst(m * r_ri, 0.0);
  if (m == 0 || r_ri == 0) return dst;
  const auto po = project_slice_right_block(src.data(), m, n_ri, 0, proj.occ, plan, work_acc);
  const auto pv = project_slice_right_block(src.data(), m, n_ri, no, proj.vir, plan, work_acc);
  const auto pc =
      project_slice_right_block(src.data(), m, n_ri, no + nv, proj.cabs, plan, work_acc);
  for (std::size_t p = 0; p < m; ++p) {
    double* drow = dst.data() + p * r_ri;
    std::copy_n(po.data() + p * ro, ro, drow);
    std::copy_n(pv.data() + p * rv, rv, drow + ro);
    std::copy_n(pc.data() + p * rc, rc, drow + ro + rv);
  }
  return dst;
}

inline void pullback_slice_right_block(const double* src, std::size_t m, std::size_t src_ld,
                                       std::size_t col_off, const double* bar_y_red,
                                       std::size_t bar_ld, std::size_t bar_off,
                                       const SmoothProjectorOp& op, double* bar_x,
                                       std::size_t bar_x_ld, std::size_t bar_x_off,
                                       std::vector<double>& u_bar_m,
                                       const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t n = op.n_orb;
  const std::size_t r = op.r;
  if (m == 0 || r == 0 || n == 0) return;
  if (op.use_global) {
    for (std::size_t p = 0; p < m; ++p) {
      double* bx = bar_x + p * bar_x_ld + bar_x_off;
      const double* by = bar_y_red + p * bar_ld + bar_off;
      for (std::size_t k = 0; k < n; ++k) bx[k] += by[k];
    }
    return;
  }
  std::vector<double> by(m * r, 0.0), by_lam(m * r, 0.0);
  for (std::size_t p = 0; p < m; ++p) {
    const double* s = bar_y_red + p * bar_ld + bar_off;
    double* d0 = by.data() + p * r;
    double* d1 = by_lam.data() + p * r;
    for (std::size_t k = 0; k < r; ++k) {
      d0[k] = s[k];
      d1[k] = s[k] * op.lam[k];
    }
  }
  std::vector<double> bx_blk(m * n, 0.0);
  tensor::cpu_gemm('N', 'T', m, n, r, by_lam.data(), op.q_basis.data(), bx_blk.data(), 1.0, 0.0,
                   plan);
  work_acc += 2 * m * n * r;
  for (std::size_t p = 0; p < m; ++p) {
    double* dst = bar_x + p * bar_x_ld + bar_x_off;
    const double* s = bx_blk.data() + p * n;
    for (std::size_t k = 0; k < n; ++k) dst[k] += s[k];
  }
  const std::size_t d = op.active_ao.size();
  if (d == 0) return;
  std::vector<double> x_blk(m * n, 0.0);
  for (std::size_t p = 0; p < m; ++p) {
    std::copy_n(src + p * src_ld + col_off, n, x_blk.data() + p * n);
  }
  // Reassociate Z [r, n] = by^T * x_blk once so both symmetric M = U_act^T diag(w) U_act
  // cotangent terms contract through r instead of m:
  //   0.5 * (U_act * X^T * by) * Q^T + 0.5 * (U_q * by^T) * X
  // = 0.5 * (U_act * Z^T) * Q^T + 0.5 * U_q * Z.
  std::vector<double> z_rn(r * n, 0.0), uz_dr(d * r, 0.0);
  tensor::cpu_gemm('T', 'N', r, n, m, by.data(), x_blk.data(), z_rn.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', d, r, n, op.u_act.data(), z_rn.data(), uz_dr.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', d, n, r, uz_dr.data(), op.q_basis.data(), u_bar_m.data(), 0.5, 1.0,
                   plan);
  tensor::cpu_gemm('N', 'N', d, n, r, op.u_q.data(), z_rn.data(), u_bar_m.data(), 0.5, 1.0, plan);
  work_acc += 2 * (r * n * m + 3 * d * n * r);
}

inline void pullback_slice_right_ri(const std::vector<double>& src,
                                    const std::vector<double>& bar_y_red, std::size_t m,
                                    const SmoothRiPairProj& proj, std::vector<double>& bar_x,
                                    SmoothRiPairAdj& adj, const tensor::CpuLinalgPlan& plan,
                                    std::size_t& work_acc) {
  const std::size_t no = proj.occ.n_orb;
  const std::size_t nv = proj.vir.n_orb;
  const std::size_t nc = proj.cabs.n_orb;
  const std::size_t n_ri = no + nv + nc;
  const std::size_t ro = proj.r_occ();
  const std::size_t rv = proj.r_vir();
  const std::size_t r_ri = proj.r_ri();
  pullback_slice_right_block(src.data(), m, n_ri, 0, bar_y_red.data(), r_ri, 0, proj.occ,
                             bar_x.data(), n_ri, 0, adj.u_bar_occ, plan, work_acc);
  pullback_slice_right_block(src.data(), m, n_ri, no, bar_y_red.data(), r_ri, ro, proj.vir,
                             bar_x.data(), n_ri, no, adj.u_bar_vir, plan, work_acc);
  pullback_slice_right_block(src.data(), m, n_ri, no + nv, bar_y_red.data(), r_ri, ro + rv,
                             proj.cabs, bar_x.data(), n_ri, no + nv, adj.u_bar_cabs, plan,
                             work_acc);
}

/** Exact pullback of a low-rank cotangent `bar_y_extra = a_m [m, k] * b_n [k, n]` (including
 * components orthogonal to `span(Q)`) through `Y = X * M` into `bar_x` and `u_bar_m`. */
inline void pullback_slice_right_block_extra(const double* src, std::size_t m, std::size_t src_ld,
                                             std::size_t col_off, const double* a_m,
                                             const double* b_n, std::size_t k_rank,
                                             const SmoothProjectorOp& op, double* bar_x,
                                             std::size_t bar_x_ld, std::size_t bar_x_off,
                                             std::vector<double>& u_bar_m,
                                             const tensor::CpuLinalgPlan& plan,
                                             std::size_t& work_acc) {
  const std::size_t n = op.n_orb;
  const std::size_t r = op.r;
  if (m == 0 || k_rank == 0 || n == 0) return;
  if (op.use_global) {
    std::vector<double> ab(m * n, 0.0);
    tensor::cpu_gemm('N', 'N', m, n, k_rank, a_m, b_n, ab.data(), 1.0, 0.0, plan);
    work_acc += 2 * m * n * k_rank;
    for (std::size_t p = 0; p < m; ++p) {
      double* bx = bar_x + p * bar_x_ld + bar_x_off;
      const double* s = ab.data() + p * n;
      for (std::size_t c = 0; c < n; ++c) bx[c] += s[c];
    }
    return;
  }
  std::vector<double> bq(k_rank * r, 0.0);
  tensor::cpu_gemm('N', 'N', k_rank, r, n, b_n, op.q_basis.data(), bq.data(), 1.0, 0.0, plan);
  for (std::size_t j = 0; j < k_rank; ++j) {
    for (std::size_t t = 0; t < r; ++t) bq[j * r + t] *= op.lam[t];
  }
  std::vector<double> abq(m * r, 0.0), bx_blk(m * n, 0.0);
  tensor::cpu_gemm('N', 'N', m, r, k_rank, a_m, bq.data(), abq.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', m, n, r, abq.data(), op.q_basis.data(), bx_blk.data(), 1.0, 0.0, plan);
  work_acc += 2 * (k_rank * r * n + m * r * k_rank + m * n * r);
  for (std::size_t p = 0; p < m; ++p) {
    double* dst = bar_x + p * bar_x_ld + bar_x_off;
    const double* s = bx_blk.data() + p * n;
    for (std::size_t c = 0; c < n; ++c) dst[c] += s[c];
  }
  const std::size_t d = op.active_ao.size();
  if (d == 0) return;
  std::vector<double> x_blk(m * n, 0.0);
  for (std::size_t p = 0; p < m; ++p) {
    std::copy_n(src + p * src_ld + col_off, n, x_blk.data() + p * n);
  }
  std::vector<double> ux(d * m, 0.0), uxa(d * k_rank, 0.0);
  tensor::cpu_gemm('N', 'T', d, m, n, op.u_act.data(), x_blk.data(), ux.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', d, k_rank, m, ux.data(), a_m, uxa.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', d, n, k_rank, uxa.data(), b_n, u_bar_m.data(), 0.5, 1.0, plan);
  std::vector<double> ubt(d * k_rank, 0.0), atx(k_rank * n, 0.0);
  tensor::cpu_gemm('N', 'T', d, k_rank, n, op.u_act.data(), b_n, ubt.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', k_rank, n, m, a_m, x_blk.data(), atx.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', d, n, k_rank, ubt.data(), atx.data(), u_bar_m.data(), 0.5, 1.0, plan);
  work_acc += 2 * (d * m * n + d * k_rank * m + d * n * k_rank + d * k_rank * n + k_rank * n * m +
                   d * n * k_rank);
}

/** Exact pullback of a purely Q-orthogonal low-rank cotangent `bar_y_perp = a_m [m, k] * b_n [k, n]`
 * (satisfying `b_n * Q == 0`, so `bar_x == 0` identically) into `u_bar_m`. */
inline void pullback_slice_right_block_perp(const double* src, std::size_t m, std::size_t src_ld,
                                            std::size_t col_off, const double* a_m,
                                            const double* b_n, std::size_t k_rank,
                                            const SmoothProjectorOp& op,
                                            std::vector<double>& u_bar_m,
                                            const tensor::CpuLinalgPlan& plan,
                                            std::size_t& work_acc) {
  const std::size_t n = op.n_orb;
  const std::size_t d = op.active_ao.size();
  if (op.use_global || m == 0 || k_rank == 0 || n == 0 || d == 0) return;
  std::vector<double> x_blk(m * n, 0.0);
  for (std::size_t p = 0; p < m; ++p) {
    std::copy_n(src + p * src_ld + col_off, n, x_blk.data() + p * n);
  }
  // Because rowspace(op.u_act) ⊆ span(op.q_basis) and b_n * Q == 0 identically, op.u_act * b_n^T
  // vanishes identically; only the 0.5 * (op.u_act * X^T * a_m) * b_n term is nonzero.
  std::vector<double> ux(d * m, 0.0), uxa(d * k_rank, 0.0);
  tensor::cpu_gemm('N', 'T', d, m, n, op.u_act.data(), x_blk.data(), ux.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', d, k_rank, m, ux.data(), a_m, uxa.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', d, n, k_rank, uxa.data(), b_n, u_bar_m.data(), 0.5, 1.0, plan);
  work_acc += 2 * (d * m * n + d * k_rank * m + d * n * k_rank);
}

/** Return basis overlap `S_ba = Q_b^T * Q_a` (`[op_b.r, op_a.r]`), handling `use_global`. */
inline std::vector<double> compute_proj_overlap(const SmoothProjectorOp& op_b,
                                                const SmoothProjectorOp& op_a,
                                                const tensor::CpuLinalgPlan& plan) {
  const std::size_t rb = op_b.r, ra = op_a.r, n = op_a.n_orb;
  std::vector<double> s(rb * ra, 0.0);
  if (rb == 0 || ra == 0 || n == 0) return s;
  if (op_b.use_global && op_a.use_global) {
    for (std::size_t i = 0; i < rb; ++i) s[i * ra + i] = 1.0;
    return s;
  }
  if (op_b.use_global) {
    return op_a.q_basis;  // [n, ra]
  }
  if (op_a.use_global) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < rb; ++j) s[j * n + i] = op_b.q_basis[i * rb + j];
    }
    return s;
  }
  tensor::cpu_gemm('T', 'N', rb, ra, n, op_b.q_basis.data(), op_a.q_basis.data(), s.data(), 1.0,
                   0.0, plan);
  return s;
}

/** Return `Q * mat_loc * Q^T` (`[n, n]`), handling `use_global`. */
inline void unproject_sym_basis_mat(const SmoothProjectorOp& op, const double* mat_loc,
                                    std::vector<double>& mat_full,
                                    const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = op.n_orb, r = op.r;
  mat_full.assign(n * n, 0.0);
  if (n == 0 || r == 0) return;
  if (op.use_global) {
    std::copy_n(mat_loc, n * n, mat_full.data());
    return;
  }
  std::vector<double> tmp(n * r, 0.0);
  tensor::cpu_gemm('N', 'N', n, r, r, op.q_basis.data(), mat_loc, tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n, n, r, tmp.data(), op.q_basis.data(), mat_full.data(), 1.0, 0.0,
                   plan);
}

/** Return `Q^T * mat_full * Q` (`[r, r]`), handling `use_global`. */
inline void project_qt_mat_q(const SmoothProjectorOp& op, const double* mat_full,
                             std::vector<double>& mat_loc, const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = op.n_orb, r = op.r;
  mat_loc.assign(r * r, 0.0);
  if (n == 0 || r == 0) return;
  if (op.use_global) {
    std::copy_n(mat_full, n * n, mat_loc.data());
    return;
  }
  std::vector<double> tmp(n * r, 0.0);
  tensor::cpu_gemm('N', 'N', n, r, n, mat_full, op.q_basis.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', r, r, n, op.q_basis.data(), tmp.data(), mat_loc.data(), 1.0, 0.0,
                   plan);
}

/** Return row `idx` of `Q` (`[r]`, or `e_idx` when `use_global`). */
inline std::vector<double> proj_basis_row(const SmoothProjectorOp& op, std::size_t idx) {
  std::vector<double> v(op.r, 0.0);
  if (op.r == 0 || idx >= op.n_orb) return v;
  if (op.use_global) {
    v[idx] = 1.0;
    return v;
  }
  std::copy_n(op.q_basis.data() + idx * op.r, op.r, v.data());
  return v;
}

/** Return `Q_a - Q_b * S_ba` (`[n, r_a]`, zero if `op_b.use_global`), where `S_ba = Q_b^T * Q_a`. */
inline std::vector<double> compute_proj_perp_diff(const SmoothProjectorOp& op_b,
                                                  const SmoothProjectorOp& op_a,
                                                  const std::vector<double>& s_ba,
                                                  const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = op_a.n_orb, ra = op_a.r, rb = op_b.r;
  std::vector<double> diff(n * ra, 0.0);
  if (op_b.use_global || n == 0 || ra == 0) return diff;
  if (op_a.use_global) {
    for (std::size_t i = 0; i < n; ++i) diff[i * n + i] = 1.0;
  } else {
    diff = op_a.q_basis;
  }
  if (rb > 0) {
    tensor::cpu_gemm('N', 'N', n, ra, rb, op_b.q_basis.data(), s_ba.data(), diff.data(), -1.0, 1.0,
                     plan);
  }
  return diff;
}

inline std::vector<double> project_mat_block(const double* mat, std::size_t mat_ld,
                                             std::size_t row_off, std::size_t col_off,
                                             const SmoothProjectorOp& op_l,
                                             const SmoothProjectorOp& op_r,
                                             const tensor::CpuLinalgPlan& plan,
                                             std::size_t& work_acc) {
  const std::size_t nl = op_l.n_orb, nr = op_r.n_orb;
  const std::size_t rl = op_l.r, rr = op_r.r;
  std::vector<double> blk(nl * nr, 0.0);
  for (std::size_t i = 0; i < nl; ++i) {
    std::copy_n(mat + (row_off + i) * mat_ld + col_off, nr, blk.data() + i * nr);
  }
  if (op_l.use_global && op_r.use_global) return blk;
  std::vector<double> mid;
  const double* mid_ptr = blk.data();
  if (!op_r.use_global) {
    mid.assign(nl * rr, 0.0);
    tensor::cpu_gemm('N', 'N', nl, rr, nr, blk.data(), op_r.q_basis.data(), mid.data(), 1.0, 0.0,
                     plan);
    work_acc += 2 * nl * rr * nr;
    mid_ptr = mid.data();
  }
  std::vector<double> out(rl * rr, 0.0);
  if (!op_l.use_global) {
    tensor::cpu_gemm('T', 'N', rl, rr, nl, op_l.q_basis.data(), mid_ptr, out.data(), 1.0, 0.0,
                     plan);
    work_acc += 2 * rl * rr * nl;
  } else {
    std::copy_n(mid_ptr, rl * rr, out.data());
  }
  for (std::size_t i = 0; i < rl; ++i) {
    const double ll = op_l.use_global ? 1.0 : op_l.lam[i];
    double* row = out.data() + i * rr;
    if (op_r.use_global) {
      for (std::size_t j = 0; j < rr; ++j) row[j] *= ll;
    } else {
      for (std::size_t j = 0; j < rr; ++j) row[j] *= ll * op_r.lam[j];
    }
  }
  return out;
}

inline std::vector<double> project_mat_ri(const std::vector<double>& mat,
                                          const SmoothRiPairProj& proj,
                                          const tensor::CpuLinalgPlan& plan,
                                          std::size_t& work_acc) {
  const std::size_t no = proj.occ.n_orb, nv = proj.vir.n_orb, nc = proj.cabs.n_orb;
  const std::size_t n_ri = no + nv + nc;
  const std::size_t ro = proj.r_occ(), rv = proj.r_vir(), rc = proj.r_cabs();
  const std::size_t r_ri = ro + rv + rc;
  std::vector<double> out(r_ri * r_ri, 0.0);
  const SmoothProjectorOp* ops[3] = {&proj.occ, &proj.vir, &proj.cabs};
  const std::size_t offs[3] = {0, no, no + nv};
  const std::size_t roffs[3] = {0, ro, ro + rv};
  const std::size_t rdims[3] = {ro, rv, rc};
  for (int bi = 0; bi < 3; ++bi) {
    for (int bj = 0; bj < 3; ++bj) {
      const auto sub =
          project_mat_block(mat.data(), n_ri, offs[bi], offs[bj], *ops[bi], *ops[bj], plan, work_acc);
      for (std::size_t i = 0; i < rdims[bi]; ++i) {
        std::copy_n(sub.data() + i * rdims[bj], rdims[bj],
                    out.data() + (roffs[bi] + i) * r_ri + roffs[bj]);
      }
    }
  }
  return out;
}

inline void pullback_mat_block(const double* mat, std::size_t mat_ld, std::size_t row_off,
                               std::size_t col_off, const double* bar_red, std::size_t bar_ld,
                               std::size_t bar_row_off, std::size_t bar_col_off,
                               const SmoothProjectorOp& op_l, const SmoothProjectorOp& op_r,
                               double* bar_mat, std::vector<double>& u_bar_l,
                               std::vector<double>& u_bar_r, const tensor::CpuLinalgPlan& plan,
                               std::size_t& work_acc) {
  const std::size_t nl = op_l.n_orb, nr = op_r.n_orb;
  const std::size_t rl = op_l.r, rr = op_r.r;
  if (nl == 0 || nr == 0 || rl == 0 || rr == 0) return;
  std::vector<double> br(rl * rr, 0.0);
  bool any_nz = false;
  for (std::size_t i = 0; i < rl; ++i) {
    const double* s = bar_red + (bar_row_off + i) * bar_ld + bar_col_off;
    double* d = br.data() + i * rr;
    for (std::size_t j = 0; j < rr; ++j) {
      d[j] = s[j];
      if (s[j] != 0.0) any_nz = true;
    }
  }
  if (!any_nz) return;
  if (op_l.use_global && op_r.use_global) {
    for (std::size_t i = 0; i < nl; ++i) {
      double* dst = bar_mat + (row_off + i) * mat_ld + col_off;
      const double* s = br.data() + i * nr;
      for (std::size_t j = 0; j < nr; ++j) dst[j] += s[j];
    }
    return;
  }

  // bar_mat += Q_l * (diag(lam_l) * br * diag(lam_r)) * Q_r^T
  std::vector<double> b_lr(rl * rr, 0.0);
  for (std::size_t i = 0; i < rl; ++i) {
    const double ll = op_l.use_global ? 1.0 : op_l.lam[i];
    for (std::size_t j = 0; j < rr; ++j) {
      const double lr = op_r.use_global ? 1.0 : op_r.lam[j];
      b_lr[i * rr + j] = br[i * rr + j] * ll * lr;
    }
  }
  std::vector<double> mid_l;
  const double* ml_ptr = b_lr.data();
  if (!op_l.use_global) {
    mid_l.assign(nl * rr, 0.0);
    tensor::cpu_gemm('N', 'N', nl, rr, rl, op_l.q_basis.data(), b_lr.data(), mid_l.data(), 1.0, 0.0,
                     plan);
    work_acc += 2 * nl * rr * rl;
    ml_ptr = mid_l.data();
  }
  std::vector<double> bm_blk(nl * nr, 0.0);
  if (!op_r.use_global) {
    tensor::cpu_gemm('N', 'T', nl, nr, rr, ml_ptr, op_r.q_basis.data(), bm_blk.data(), 1.0, 0.0,
                     plan);
    work_acc += 2 * nl * nr * rr;
  } else {
    std::copy_n(ml_ptr, nl * nr, bm_blk.data());
  }
  for (std::size_t i = 0; i < nl; ++i) {
    double* dst = bar_mat + (row_off + i) * mat_ld + col_off;
    const double* s = bm_blk.data() + i * nr;
    for (std::size_t j = 0; j < nr; ++j) dst[j] += s[j];
  }

  // Extract mat block [nl, nr] for M_l / M_r pullbacks.
  std::vector<double> m_blk(nl * nr, 0.0);
  for (std::size_t i = 0; i < nl; ++i) {
    std::copy_n(mat + (row_off + i) * mat_ld + col_off, nr, m_blk.data() + i * nr);
  }
  // Pullback to M_l: Z_l [nl, rl] = m_blk * (Q_r * diag(lam_r) * br^T)
  if (!op_l.use_global && !op_l.active_ao.empty()) {
    const std::size_t dl = op_l.active_ao.size();
    std::vector<double> brt_lr(rr * rl, 0.0);
    for (std::size_t j = 0; j < rr; ++j) {
      const double lr = op_r.use_global ? 1.0 : op_r.lam[j];
      for (std::size_t i = 0; i < rl; ++i) brt_lr[j * rl + i] = lr * br[i * rr + j];
    }
    std::vector<double> tmp_r;
    const double* tr_ptr = brt_lr.data();
    if (!op_r.use_global) {
      tmp_r.assign(nr * rl, 0.0);
      tensor::cpu_gemm('N', 'N', nr, rl, rr, op_r.q_basis.data(), brt_lr.data(), tmp_r.data(), 1.0,
                       0.0, plan);
      work_acc += 2 * nr * rl * rr;
      tr_ptr = tmp_r.data();
    }
    std::vector<double> z_l(nl * rl, 0.0), uz_l(dl * rl, 0.0);
    tensor::cpu_gemm('N', 'N', nl, rl, nr, m_blk.data(), tr_ptr, z_l.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', dl, rl, nl, op_l.u_act.data(), z_l.data(), uz_l.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', dl, nl, rl, uz_l.data(), op_l.q_basis.data(), u_bar_l.data(), 0.5,
                     1.0, plan);
    tensor::cpu_gemm('N', 'T', dl, nl, rl, op_l.u_q.data(), z_l.data(), u_bar_l.data(), 0.5, 1.0,
                     plan);
    work_acc += 2 * (nl * rl * nr + dl * rl * nl + 2 * dl * nl * rl);
  }
  // Pullback to M_r: Z_r [nr, rr] = m_blk^T * (Q_l * diag(lam_l) * br)
  if (!op_r.use_global && !op_r.active_ao.empty()) {
    const std::size_t dr = op_r.active_ao.size();
    std::vector<double> ll_br(rl * rr, 0.0);
    for (std::size_t i = 0; i < rl; ++i) {
      const double ll = op_l.use_global ? 1.0 : op_l.lam[i];
      for (std::size_t j = 0; j < rr; ++j) ll_br[i * rr + j] = ll * br[i * rr + j];
    }
    std::vector<double> tmp_l;
    const double* tl_ptr = ll_br.data();
    if (!op_l.use_global) {
      tmp_l.assign(nl * rr, 0.0);
      tensor::cpu_gemm('N', 'N', nl, rr, rl, op_l.q_basis.data(), ll_br.data(), tmp_l.data(), 1.0,
                       0.0, plan);
      work_acc += 2 * nl * rr * rl;
      tl_ptr = tmp_l.data();
    }
    std::vector<double> z_r(nr * rr, 0.0), uz_r(dr * rr, 0.0);
    tensor::cpu_gemm('T', 'N', nr, rr, nl, m_blk.data(), tl_ptr, z_r.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', dr, rr, nr, op_r.u_act.data(), z_r.data(), uz_r.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', dr, nr, rr, uz_r.data(), op_r.q_basis.data(), u_bar_r.data(), 0.5,
                     1.0, plan);
    tensor::cpu_gemm('N', 'T', dr, nr, rr, op_r.u_q.data(), z_r.data(), u_bar_r.data(), 0.5, 1.0,
                     plan);
    work_acc += 2 * (nr * rr * nl + dr * rr * nr + 2 * dr * nr * rr);
  }
}

inline void pullback_mat_ri(const std::vector<double>& mat, const double* bar_red,
                            const SmoothRiPairProj& proj, std::vector<double>& bar_mat,
                            SmoothRiPairAdj& adj, const tensor::CpuLinalgPlan& plan,
                            std::size_t& work_acc) {
  const std::size_t no = proj.occ.n_orb, nv = proj.vir.n_orb, nc = proj.cabs.n_orb;
  const std::size_t n_ri = no + nv + nc;
  const std::size_t ro = proj.r_occ(), rv = proj.r_vir(), r_ri = proj.r_ri();
  const SmoothProjectorOp* ops[3] = {&proj.occ, &proj.vir, &proj.cabs};
  std::vector<double>* ubs[3] = {&adj.u_bar_occ, &adj.u_bar_vir, &adj.u_bar_cabs};
  const std::size_t offs[3] = {0, no, no + nv};
  const std::size_t roffs[3] = {0, ro, ro + rv};
  for (int bi = 0; bi < 3; ++bi) {
    for (int bj = 0; bj < 3; ++bj) {
      pullback_mat_block(mat.data(), n_ri, offs[bi], offs[bj], bar_red, r_ri, roffs[bi], roffs[bj],
                         *ops[bi], *ops[bj], bar_mat.data(), *ubs[bi], *ubs[bj], plan, work_acc);
    }
  }
}

/** Scatter per-pair `u_bar_m [d, n_orb]` and `bar_w_extra [d]` into global `bar_u_acc [n_ao, n_orb]`
 * and `bar_w_ao`. */
inline void finalize_smooth_projector_adj(const SmoothProjectorOp& op,
                                          std::vector<double>& u_bar_m,
                                          const std::vector<double>& bar_w_extra,
                                          std::vector<double>& bar_u_acc,
                                          std::vector<double>& bar_w_ao) {
  const std::size_t d = op.active_ao.size();
  const std::size_t n = op.n_orb;
  if (op.use_global || d == 0 || n == 0) return;
  const bool any_u = std::any_of(u_bar_m.begin(), u_bar_m.end(), [](double v) { return v != 0.0; });
  for (std::size_t u = 0; u < d; ++u) {
    const std::size_t mu = op.active_ao[u];
    double bw = (u < bar_w_extra.size()) ? bar_w_extra[u] : 0.0;
    if (any_u) {
      double* ubr = u_bar_m.data() + u * n;
      for (std::size_t fx : op.fixed_indices) ubr[fx] = 0.0;
      const double wm = op.w_act[u];
      const double* uar = op.u_act.data() + u * n;
      double* dst = bar_u_acc.data() + mu * n;
      for (std::size_t k = 0; k < n; ++k) {
        bw += ubr[k] * uar[k];
        dst[k] += 2.0 * wm * ubr[k];
      }
    }
    bar_w_ao[mu] += bw;
  }
}

/** Exact Daleckii-Krein Frechet VJP of `U = S^{1/2} * C` (`[n_ao, n_orb]`) into `bar_c_out` and
 * `bar_s_out` (`[n_ao, n_ao]`). */
inline void pullback_s_half_u_cotangent(const tensor::CpuSymmetricEigenResult& s_eig,
                                        const std::vector<double>& s_half,
                                        const std::vector<double>& c_mat,
                                        const std::vector<double>& bar_u, std::size_t n_ao,
                                        std::size_t n_orb, std::vector<double>& bar_c_out,
                                        std::vector<double>& bar_s_out,
                                        const tensor::CpuLinalgPlan& plan) {
  if (n_ao == 0 || n_orb == 0 || bar_u.empty()) return;
  if (!std::any_of(bar_u.begin(), bar_u.end(), [](double v) { return v != 0.0; })) return;
  // bar_C += S^{1/2} * bar_U
  tensor::cpu_gemm('N', 'N', n_ao, n_orb, n_ao, s_half.data(), bar_u.data(), bar_c_out.data(), 1.0,
                   1.0, plan);
  // bar_S_half = 0.5 * (bar_U * C^T + C * bar_U^T)
  std::vector<double> bar_sh(n_ao * n_ao, 0.0);
  tensor::cpu_gemm('N', 'T', n_ao, n_ao, n_orb, bar_u.data(), c_mat.data(), bar_sh.data(), 0.5, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', n_ao, n_ao, n_orb, c_mat.data(), bar_u.data(), bar_sh.data(), 0.5, 1.0,
                   plan);
  // Daleckii-Krein: V * ( (V^T bar_S_half V) / (sqrt(ev_p) + sqrt(ev_q)) ) * V^T
  std::vector<double> tmp(n_ao * n_ao, 0.0), g_mat(n_ao * n_ao, 0.0);
  tensor::cpu_gemm('N', 'N', n_ao, n_ao, n_ao, bar_sh.data(), s_eig.vectors.data(), tmp.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_ao, n_ao, n_ao, s_eig.vectors.data(), tmp.data(), g_mat.data(), 1.0,
                   0.0, plan);
  for (std::size_t p = 0; p < n_ao; ++p) {
    const double sp = s_eig.values[p] > 1.0e-14 ? std::sqrt(s_eig.values[p]) : 0.0;
    for (std::size_t q = 0; q < n_ao; ++q) {
      const double sq = s_eig.values[q] > 1.0e-14 ? std::sqrt(s_eig.values[q]) : 0.0;
      const double denom = sp + sq;
      g_mat[p * n_ao + q] = (denom > 1.0e-14) ? (g_mat[p * n_ao + q] / denom) : 0.0;
    }
  }
  tensor::cpu_gemm('N', 'N', n_ao, n_ao, n_ao, s_eig.vectors.data(), g_mat.data(), tmp.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', n_ao, n_ao, n_ao, tmp.data(), s_eig.vectors.data(), bar_s_out.data(),
                   1.0, 1.0, plan);
}

// =================================================================================================
// O(1)-per-pair AO-factorized RI projector caches & batched reverse-mode adjoints (#3621 §4).
// =================================================================================================

struct RiAoBasisCache {
  bool active{false};
  std::size_t n_ao[3]{0, 0, 0};
  std::size_t n_orb[3]{0, 0, 0};
  const double* u_ptr[3]{nullptr, nullptr, nullptr};
  std::vector<double> p_ao[3];  // p_ao[b] = U_b * U_b^T [n_ao[b], n_ao[b]]
};

inline RiAoBasisCache build_ri_ao_basis_cache(const std::vector<double>& u_occ,
                                              const std::vector<double>& u_vir,
                                              const std::vector<double>& u_cabs,
                                              std::size_t n_obs_ao, std::size_t n_ri_ao,
                                              std::size_t n_occ, std::size_t n_vir,
                                              std::size_t n_cabs,
                                              const tensor::CpuLinalgPlan& plan) {
  RiAoBasisCache c{};
  c.active = true;
  c.n_ao[0] = n_obs_ao;
  c.n_ao[1] = n_obs_ao;
  c.n_ao[2] = n_ri_ao;
  c.n_orb[0] = n_occ;
  c.n_orb[1] = n_vir;
  c.n_orb[2] = n_cabs;
  c.u_ptr[0] = u_occ.empty() ? nullptr : u_occ.data();
  c.u_ptr[1] = u_vir.empty() ? nullptr : u_vir.data();
  c.u_ptr[2] = u_cabs.empty() ? nullptr : u_cabs.data();
  for (int b = 0; b < 3; ++b) {
    c.p_ao[b].assign(c.n_ao[b] * c.n_ao[b], 0.0);
    if (c.n_ao[b] > 0 && c.n_orb[b] > 0 && c.u_ptr[b] != nullptr) {
      tensor::cpu_gemm('N', 'T', c.n_ao[b], c.n_ao[b], c.n_orb[b], c.u_ptr[b], c.u_ptr[b],
                       c.p_ao[b].data(), 1.0, 0.0, plan);
    }
  }
  return c;
}

/** O(d^2 * r) basis overlap `Q_b^T * Q_a` using precomputed `P_ao = U * U^T` when both projectors
 * are AO-factorized; falls back transparently to `compute_proj_overlap`. */
inline std::vector<double> compute_proj_overlap_fast(const SmoothProjectorOp& op_b,
                                                     const SmoothProjectorOp& op_a, int blk,
                                                     const RiAoBasisCache& basis,
                                                     const tensor::CpuLinalgPlan& plan) {
  if (!basis.active || !op_b.has_ao_factor || !op_a.has_ao_factor) {
    return compute_proj_overlap(op_b, op_a, plan);
  }
  const std::size_t rb = op_b.r, ra = op_a.r;
  std::vector<double> s(rb * ra, 0.0);
  if (rb == 0 || ra == 0) return s;
  const std::size_t db = op_b.active_ao.size(), da = op_a.active_ao.size();
  const std::size_t n_ao = basis.n_ao[blk], n_orb = basis.n_orb[blk];
  const double* p_ao = basis.p_ao[blk].data();
  const double* u_raw = basis.u_ptr[blk];
  if (db > 0 && da > 0) {
    std::vector<double> p_sub(db * da, 0.0), tmp(db * ra, 0.0);
    for (std::size_t u = 0; u < db; ++u) {
      const double* prow = p_ao + op_b.active_ao[u] * n_ao;
      double* dst = p_sub.data() + u * da;
      for (std::size_t v = 0; v < da; ++v) dst[v] = prow[op_a.active_ao[v]];
    }
    tensor::cpu_gemm('N', 'N', db, ra, da, p_sub.data(), op_a.t_ao.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', rb, ra, db, op_b.t_ao.data(), tmp.data(), s.data(), 1.0, 1.0, plan);
  }
  const std::size_t nfb = op_b.fixed_indices.size(), nfa = op_a.fixed_indices.size();
  if (nfb > 0 && da > 0) {
    std::vector<double> u_fa(nfb * da, 0.0), tmp(nfb * ra, 0.0);
    for (std::size_t f = 0; f < nfb; ++f) {
      const std::size_t fx = op_b.fixed_indices[f];
      for (std::size_t v = 0; v < da; ++v) u_fa[f * da + v] = u_raw[op_a.active_ao[v] * n_orb + fx];
    }
    tensor::cpu_gemm('N', 'N', nfb, ra, da, u_fa.data(), op_a.t_ao.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', rb, ra, nfb, op_b.t_fix.data(), tmp.data(), s.data(), 1.0, 1.0,
                     plan);
  }
  if (db > 0 && nfa > 0) {
    std::vector<double> u_af(db * nfa, 0.0), tmp(db * ra, 0.0);
    for (std::size_t u = 0; u < db; ++u) {
      const double* urow = u_raw + op_b.active_ao[u] * n_orb;
      for (std::size_t f = 0; f < nfa; ++f) u_af[u * nfa + f] = urow[op_a.fixed_indices[f]];
    }
    tensor::cpu_gemm('N', 'N', db, ra, nfa, u_af.data(), op_a.t_fix.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', rb, ra, db, op_b.t_ao.data(), tmp.data(), s.data(), 1.0, 1.0, plan);
  }
  if (nfb > 0 && nfa > 0) {
    for (std::size_t fb = 0; fb < nfb; ++fb) {
      for (std::size_t fa = 0; fa < nfa; ++fa) {
        if (op_b.fixed_indices[fb] != op_a.fixed_indices[fa]) continue;
        for (std::size_t i = 0; i < rb; ++i) {
          const double tb = op_b.t_fix[fb * rb + i];
          if (tb == 0.0) continue;
          for (std::size_t j = 0; j < ra; ++j) s[i * ra + j] += tb * op_a.t_fix[fa * ra + j];
        }
      }
    }
  }
  return s;
}

/** Precomputed AO-space representation of a symmetric [n_ri, n_ri] matrix (Fock or Exchange). */
struct RiMatAoCache {
  bool active{false};
  std::size_t n_ri{0};
  const double* mat_ptr{nullptr};
  std::vector<double> u_m[3][3];    // u_m[b1][b2] = U_{b1} * M[b1, b2] [n_ao[b1], n_orb[b2]]
  std::vector<double> m_ao[3][3];   // m_ao[b1][b2] = u_m[b1][b2] * U_{b2}^T [n_ao[b1], n_ao[b2]]
  std::vector<double> m_fix_ao[3];  // m_fix_ao[b2] = M[occ, b2] * U_{b2}^T [n_occ, n_ao[b2]]
};

inline RiMatAoCache build_ri_mat_ao_cache(const std::vector<double>& mat,
                                          const RiAoBasisCache& basis,
                                          const tensor::CpuLinalgPlan& plan) {
  RiMatAoCache c{};
  if (!basis.active) return c;
  c.active = true;
  c.n_ri = basis.n_orb[0] + basis.n_orb[1] + basis.n_orb[2];
  c.mat_ptr = mat.data();
  const std::size_t offs[3] = {0, basis.n_orb[0], basis.n_orb[0] + basis.n_orb[1]};
  for (int b1 = 0; b1 < 3; ++b1) {
    for (int b2 = 0; b2 < 3; ++b2) {
      const std::size_t nl = basis.n_orb[b1], nr = basis.n_orb[b2];
      const std::size_t na1 = basis.n_ao[b1], na2 = basis.n_ao[b2];
      c.u_m[b1][b2].assign(na1 * nr, 0.0);
      c.m_ao[b1][b2].assign(na1 * na2, 0.0);
      if (nl == 0 || nr == 0 || na1 == 0 || na2 == 0) continue;
      std::vector<double> blk(nl * nr, 0.0);
      for (std::size_t i = 0; i < nl; ++i) {
        std::copy_n(mat.data() + (offs[b1] + i) * c.n_ri + offs[b2], nr, blk.data() + i * nr);
      }
      tensor::cpu_gemm('N', 'N', na1, nr, nl, basis.u_ptr[b1], blk.data(), c.u_m[b1][b2].data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', na1, na2, nr, c.u_m[b1][b2].data(), basis.u_ptr[b2],
                       c.m_ao[b1][b2].data(), 1.0, 0.0, plan);
      if (b1 == 0) {
        c.m_fix_ao[b2].assign(nl * na2, 0.0);
        tensor::cpu_gemm('N', 'T', nl, na2, nr, blk.data(), basis.u_ptr[b2], c.m_fix_ao[b2].data(),
                         1.0, 0.0, plan);
      }
    }
  }
  return c;
}

inline std::vector<double> project_mat_block_fast(int b1, int b2, const RiMatAoCache& cache,
                                                  const RiAoBasisCache& basis,
                                                  const SmoothProjectorOp& op_l,
                                                  const SmoothProjectorOp& op_r,
                                                  const tensor::CpuLinalgPlan& plan,
                                                  std::size_t& work_acc) {
  const std::size_t offs[3] = {0, basis.n_orb[0], basis.n_orb[0] + basis.n_orb[1]};
  if (!cache.active) {
    return project_mat_block(cache.mat_ptr, cache.n_ri, offs[b1], offs[b2], op_l, op_r, plan,
                             work_acc);
  }
  const std::size_t rl = op_l.r, rr = op_r.r;
  // One-sided AO-factorized shortcut when block 0 (occ) has d >= n_occ while the partner block is
  // AO-factorized: uses cached m_fix_ao = M[occ, b] * U_b^T to avoid touching n_vir / n_cabs!
  if (b1 == 0 && !op_l.has_ao_factor && op_r.has_ao_factor) {
    std::vector<double> out(rl * rr, 0.0);
    if (rl == 0 || rr == 0) return out;
    const std::size_t n_occ = basis.n_orb[0], dr = op_r.active_ao.size(), na2 = basis.n_ao[b2];
    const std::size_t nfr = op_r.fixed_indices.size();
    std::vector<double> mid(n_occ * rr, 0.0);
    if (dr > 0) {
      std::vector<double> m_fa(n_occ * dr, 0.0);
      const double* src = cache.m_fix_ao[b2].data();
      for (std::size_t o = 0; o < n_occ; ++o) {
        const double* row = src + o * na2;
        for (std::size_t v = 0; v < dr; ++v) m_fa[o * dr + v] = row[op_r.active_ao[v]];
      }
      tensor::cpu_gemm('N', 'N', n_occ, rr, dr, m_fa.data(), op_r.t_ao.data(), mid.data(), 1.0, 0.0,
                       plan);
      work_acc += 2 * n_occ * rr * dr;
    }
    if (nfr > 0) {
      std::vector<double> m_ff(n_occ * nfr, 0.0);
      for (std::size_t o = 0; o < n_occ; ++o) {
        for (std::size_t f = 0; f < nfr; ++f) {
          m_ff[o * nfr + f] = cache.mat_ptr[o * cache.n_ri + offs[b2] + op_r.fixed_indices[f]];
        }
      }
      tensor::cpu_gemm('N', 'N', n_occ, rr, nfr, m_ff.data(), op_r.t_fix.data(), mid.data(), 1.0,
                       1.0, plan);
      work_acc += 2 * n_occ * rr * nfr;
    }
    if (op_l.use_global) {
      out = std::move(mid);
    } else {
      tensor::cpu_gemm('T', 'N', rl, rr, n_occ, op_l.q_basis.data(), mid.data(), out.data(), 1.0,
                       0.0, plan);
      work_acc += 2 * rl * rr * n_occ;
    }
    for (std::size_t i = 0; i < rl; ++i) {
      const double ll = op_l.use_global ? 1.0 : op_l.lam[i];
      double* row = out.data() + i * rr;
      for (std::size_t j = 0; j < rr; ++j) row[j] *= ll * op_r.lam[j];
    }
    return out;
  }
  if (b2 == 0 && op_l.has_ao_factor && !op_r.has_ao_factor) {
    const auto out_t = project_mat_block_fast(b2, b1, cache, basis, op_r, op_l, plan, work_acc);
    std::vector<double> out(rl * rr, 0.0);
    for (std::size_t i = 0; i < rl; ++i) {
      for (std::size_t j = 0; j < rr; ++j) out[i * rr + j] = out_t[j * rl + i];
    }
    return out;
  }
  if (!op_l.has_ao_factor || !op_r.has_ao_factor) {
    return project_mat_block(cache.mat_ptr, cache.n_ri, offs[b1], offs[b2], op_l, op_r, plan,
                             work_acc);
  }
  std::vector<double> out(rl * rr, 0.0);
  if (rl == 0 || rr == 0) return out;
  const std::size_t dl = op_l.active_ao.size(), dr = op_r.active_ao.size();
  const std::size_t na1 = basis.n_ao[b1], na2 = basis.n_ao[b2];
  const std::size_t nfl = op_l.fixed_indices.size(), nfr = op_r.fixed_indices.size();

  if (dl > 0 && dr > 0) {
    std::vector<double> m_sub(dl * dr, 0.0), tmp(dl * rr, 0.0);
    const double* mao = cache.m_ao[b1][b2].data();
    for (std::size_t u = 0; u < dl; ++u) {
      const double* row = mao + op_l.active_ao[u] * na2;
      double* dst = m_sub.data() + u * dr;
      for (std::size_t v = 0; v < dr; ++v) dst[v] = row[op_r.active_ao[v]];
    }
    tensor::cpu_gemm('N', 'N', dl, rr, dr, m_sub.data(), op_r.t_ao.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', rl, rr, dl, op_l.t_ao.data(), tmp.data(), out.data(), 1.0, 1.0,
                     plan);
    work_acc += 2 * (dl * rr * dr + rl * rr * dl);
  }
  if (nfl > 0 && dr > 0) {
    std::vector<double> m_fa(nfl * dr, 0.0), tmp(nfl * rr, 0.0);
    const double* mfa = cache.m_fix_ao[b2].data();
    for (std::size_t f = 0; f < nfl; ++f) {
      const double* row = mfa + op_l.fixed_indices[f] * na2;
      for (std::size_t v = 0; v < dr; ++v) m_fa[f * dr + v] = row[op_r.active_ao[v]];
    }
    tensor::cpu_gemm('N', 'N', nfl, rr, dr, m_fa.data(), op_r.t_ao.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', rl, rr, nfl, op_l.t_fix.data(), tmp.data(), out.data(), 1.0, 1.0,
                     plan);
    work_acc += 2 * (nfl * rr * dr + rl * rr * nfl);
  }
  if (dl > 0 && nfr > 0) {
    std::vector<double> m_af(dl * nfr, 0.0), tmp(dl * rr, 0.0);
    const double* mfa1 = cache.m_fix_ao[b1].data();
    for (std::size_t u = 0; u < dl; ++u) {
      const std::size_t mu = op_l.active_ao[u];
      for (std::size_t f = 0; f < nfr; ++f) {
        m_af[u * nfr + f] = mfa1[op_r.fixed_indices[f] * na1 + mu];
      }
    }
    tensor::cpu_gemm('N', 'N', dl, rr, nfr, m_af.data(), op_r.t_fix.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', rl, rr, dl, op_l.t_ao.data(), tmp.data(), out.data(), 1.0, 1.0,
                     plan);
    work_acc += 2 * (dl * rr * nfr + rl * rr * dl);
  }
  if (nfl > 0 && nfr > 0) {
    std::vector<double> m_ff(nfl * nfr, 0.0), tmp(nfl * rr, 0.0);
    for (std::size_t fl = 0; fl < nfl; ++fl) {
      for (std::size_t fr = 0; fr < nfr; ++fr) {
        m_ff[fl * nfr + fr] =
            cache.mat_ptr[(offs[b1] + op_l.fixed_indices[fl]) * cache.n_ri +
                          (offs[b2] + op_r.fixed_indices[fr])];
      }
    }
    tensor::cpu_gemm('N', 'N', nfl, rr, nfr, m_ff.data(), op_r.t_fix.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', rl, rr, nfl, op_l.t_fix.data(), tmp.data(), out.data(), 1.0, 1.0,
                     plan);
  }
  for (std::size_t i = 0; i < rl; ++i) {
    const double ll = op_l.lam[i];
    double* row = out.data() + i * rr;
    for (std::size_t j = 0; j < rr; ++j) row[j] *= ll * op_r.lam[j];
  }
  return out;
}

inline std::vector<double> project_mat_ri_fast(const RiMatAoCache& cache,
                                               const RiAoBasisCache& basis,
                                               const SmoothRiPairProj& proj,
                                               const tensor::CpuLinalgPlan& plan,
                                               std::size_t& work_acc) {
  const std::size_t ro = proj.r_occ(), rv = proj.r_vir(), rc = proj.r_cabs();
  const std::size_t r_ri = ro + rv + rc;
  std::vector<double> out(r_ri * r_ri, 0.0);
  const SmoothProjectorOp* ops[3] = {&proj.occ, &proj.vir, &proj.cabs};
  const std::size_t roffs[3] = {0, ro, ro + rv};
  const std::size_t rdims[3] = {ro, rv, rc};
  for (int bi = 0; bi < 3; ++bi) {
    for (int bj = 0; bj < 3; ++bj) {
      const auto sub =
          project_mat_block_fast(bi, bj, cache, basis, *ops[bi], *ops[bj], plan, work_acc);
      for (std::size_t i = 0; i < rdims[bi]; ++i) {
        std::copy_n(sub.data() + i * rdims[bj], rdims[bj],
                    out.data() + (roffs[bi] + i) * r_ri + roffs[bj]);
      }
    }
  }
  return out;
}

/** Deferred AO-space accumulator for exact O(1)-per-pair pullback of symmetric RI matrices. */
struct RiMatAoAdj {
  bool active{false};
  bool touched{false};
  std::vector<double> bar_m_ao[3][3];     // [n_ao[b1], n_ao[b2]]
  std::vector<double> bar_m_fix_ao[3];    // [n_occ, n_ao[b2]]
  std::vector<double> bar_m_ao_fix[3];    // [n_ao[b1], n_occ]
  std::vector<double> bar_m_ff;           // [n_occ, n_occ]
  std::vector<double> bar_u_from_u[3];    // [n_ao[b], n_ao[b]]
  std::vector<double> bar_u_from_um[3][3];// [n_ao[b1], n_ao[b2]]
  std::vector<double> bar_u_from_mfix[3]; // [n_ao[b1], n_occ]
  std::vector<double> bar_u_direct_occ;   // [n_obs_ao, n_occ]

  explicit RiMatAoAdj(const RiAoBasisCache& basis) : active(basis.active) {
    if (!active) return;
    for (int b1 = 0; b1 < 3; ++b1) {
      bar_m_fix_ao[b1].assign(basis.n_orb[0] * basis.n_ao[b1], 0.0);
      bar_m_ao_fix[b1].assign(basis.n_ao[b1] * basis.n_orb[0], 0.0);
      bar_u_from_u[b1].assign(basis.n_ao[b1] * basis.n_ao[b1], 0.0);
      bar_u_from_mfix[b1].assign(basis.n_ao[b1] * basis.n_orb[0], 0.0);
      for (int b2 = 0; b2 < 3; ++b2) {
        bar_m_ao[b1][b2].assign(basis.n_ao[b1] * basis.n_ao[b2], 0.0);
        bar_u_from_um[b1][b2].assign(basis.n_ao[b1] * basis.n_ao[b2], 0.0);
      }
    }
    bar_m_ff.assign(basis.n_orb[0] * basis.n_orb[0], 0.0);
    bar_u_direct_occ.assign(basis.n_ao[0] * basis.n_orb[0], 0.0);
  }
};

inline void pullback_mat_one_side_fast(int b1, int b2, const RiMatAoCache& cache,
                                       const RiAoBasisCache& basis, const SmoothProjectorOp& op_1,
                                       const SmoothProjectorOp& op_2,
                                       const std::vector<double>& br_12,
                                       std::vector<double>& bar_w_1, RiMatAoAdj& madj,
                                       const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t d1 = op_1.active_ao.size(), d2 = op_2.active_ao.size();
  const std::size_t r1 = op_1.r, r2 = op_2.r;
  if (d1 == 0 || r1 == 0 || r2 == 0) return;
  const std::size_t na1 = basis.n_ao[b1], na2 = basis.n_ao[b2], n_occ = basis.n_orb[0];
  const std::size_t nf1 = op_1.fixed_indices.size(), nf2 = op_2.fixed_indices.size();
  const double* u0 = basis.u_ptr[0];

  // brt_lr [r2, r1] = diag(lam_2) * br_12^T; br_lr [r1, r2] = br_12 * diag(lam_2)
  std::vector<double> brt_lr(r2 * r1, 0.0), br_lr(r1 * r2, 0.0);
  for (std::size_t i = 0; i < r1; ++i) {
    for (std::size_t j = 0; j < r2; ++j) {
      const double v = br_12[i * r2 + j] * op_2.lam[j];
      br_lr[i * r2 + j] = v;
      brt_lr[j * r1 + i] = v;
    }
  }

  // M_act_ao [d1, d2] = U_act1 * M[b1, b2] * U_2[act2]^T
  // M_act_fix [d1, nf2] = U_act1 * M[b1, fix2]
  std::vector<double> m_act_ao(d1 * d2, 0.0);
  if (d2 > 0) {
    const double* mao = cache.m_ao[b1][b2].data();
    const double* mfa2 = cache.m_fix_ao[b2].data();
    for (std::size_t u = 0; u < d1; ++u) {
      const std::size_t mu = op_1.active_ao[u];
      const double* mrow = mao + mu * na2;
      double* dst = m_act_ao.data() + u * d2;
      for (std::size_t v = 0; v < d2; ++v) dst[v] = mrow[op_2.active_ao[v]];
      for (std::size_t f1 = 0; f1 < nf1; ++f1) {
        const std::size_t fx1 = op_1.fixed_indices[f1];
        const double uval = u0[mu * n_occ + fx1];
        const double* frow = mfa2 + fx1 * na2;
        for (std::size_t v = 0; v < d2; ++v) dst[v] -= uval * frow[op_2.active_ao[v]];
      }
    }
  }
  std::vector<double> m_act_fix(d1 * nf2, 0.0);
  if (nf2 > 0) {
    const double* mfa1 = cache.m_fix_ao[b1].data();
    for (std::size_t u = 0; u < d1; ++u) {
      const std::size_t mu = op_1.active_ao[u];
      for (std::size_t f2 = 0; f2 < nf2; ++f2) {
        const std::size_t fx2 = op_2.fixed_indices[f2];
        double val = mfa1[fx2 * na1 + mu];
        for (std::size_t f1 = 0; f1 < nf1; ++f1) {
          const std::size_t fx1 = op_1.fixed_indices[f1];
          val -= u0[mu * n_occ + fx1] * cache.mat_ptr[fx1 * cache.n_ri + fx2];
        }
        m_act_fix[u * nf2 + f2] = val;
      }
    }
  }

  // Term 1: C1 [d1, r1] = (U_act1 * M12 * Q2) * brt_lr; X1 [d1, d1] = 0.5 * C1 * T_ao1^T
  std::vector<double> um_q2(d1 * r2, 0.0);
  if (d2 > 0) {
    tensor::cpu_gemm('N', 'N', d1, r2, d2, m_act_ao.data(), op_2.t_ao.data(), um_q2.data(), 1.0,
                     0.0, plan);
    work_acc += 2 * d1 * r2 * d2;
  }
  if (nf2 > 0) {
    tensor::cpu_gemm('N', 'N', d1, r2, nf2, m_act_fix.data(), op_2.t_fix.data(), um_q2.data(), 1.0,
                     1.0, plan);
    work_acc += 2 * d1 * r2 * nf2;
  }
  std::vector<double> c1(d1 * r1, 0.0), x1(d1 * d1, 0.0);
  tensor::cpu_gemm('N', 'N', d1, r1, r2, um_q2.data(), brt_lr.data(), c1.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', d1, d1, r1, c1.data(), op_1.t_ao.data(), x1.data(), 0.5, 0.0, plan);
  work_acc += 2 * (d1 * r1 * r2 + d1 * d1 * r1);
  double* buu = madj.bar_u_from_u[b1].data();
  for (std::size_t u = 0; u < d1; ++u) {
    const std::size_t mu = op_1.active_ao[u];
    const double w2 = 2.0 * op_1.w_act[u];
    double bw = 0.0;
    double* buu_row = buu + mu * na1;
    const double* x1_row = x1.data() + u * d1;
    for (std::size_t v = 0; v < d1; ++v) {
      const double xv = x1_row[v];
      bw += xv * op_1.g0_ao[v * d1 + u];
      buu_row[op_1.active_ao[v]] += w2 * xv;
    }
    bar_w_1[u] += bw;
    if (nf1 > 0) {
      for (std::size_t fx1 : op_1.fixed_indices) {
        double s = 0.0;
        for (std::size_t v = 0; v < d1; ++v) s += x1_row[v] * u0[op_1.active_ao[v] * n_occ + fx1];
        madj.bar_u_direct_occ[mu * n_occ + fx1] -= w2 * s;
      }
    }
  }

  // Term 2: D2 [d1, r2] = 0.5 * u_q1 * br_lr; X2 [d1, d2] = D2 * T_ao2^T; Y2 [d1, nf2] = D2 * T_fix2^T
  std::vector<double> d2_mat(d1 * r2, 0.0);
  tensor::cpu_gemm('N', 'N', d1, r2, r1, op_1.u_q.data(), br_lr.data(), d2_mat.data(), 0.5, 0.0,
                   plan);
  work_acc += 2 * d1 * r2 * r1;
  std::vector<double> x2(d1 * d2, 0.0), y2(d1 * nf2, 0.0);
  if (d2 > 0) {
    tensor::cpu_gemm('N', 'T', d1, d2, r2, d2_mat.data(), op_2.t_ao.data(), x2.data(), 1.0, 0.0,
                     plan);
    work_acc += 2 * d1 * d2 * r2;
  }
  if (nf2 > 0) {
    tensor::cpu_gemm('N', 'T', d1, nf2, r2, d2_mat.data(), op_2.t_fix.data(), y2.data(), 1.0, 0.0,
                     plan);
    work_acc += 2 * d1 * nf2 * r2;
  }
  double* bum = madj.bar_u_from_um[b1][b2].data();
  double* bmf = madj.bar_u_from_mfix[b1].data();
  const double* mfa2 = cache.m_fix_ao[b2].data();
  for (std::size_t u = 0; u < d1; ++u) {
    const std::size_t mu = op_1.active_ao[u];
    const double w2 = 2.0 * op_1.w_act[u];
    double bw = 0.0;
    if (d2 > 0) {
      double* bum_row = bum + mu * na2;
      const double* x2_row = x2.data() + u * d2;
      const double* ma_row = m_act_ao.data() + u * d2;
      for (std::size_t v = 0; v < d2; ++v) {
        const double xv = x2_row[v];
        bw += xv * ma_row[v];
        bum_row[op_2.active_ao[v]] += w2 * xv;
      }
    }
    if (nf2 > 0) {
      double* bmf_row = bmf + mu * n_occ;
      const double* y2_row = y2.data() + u * nf2;
      const double* mf_row = m_act_fix.data() + u * nf2;
      for (std::size_t f2 = 0; f2 < nf2; ++f2) {
        bw += y2_row[f2] * mf_row[f2];
        bmf_row[op_2.fixed_indices[f2]] += w2 * y2_row[f2];
      }
    }
    bar_w_1[u] += bw;
    if (nf1 > 0) {
      for (std::size_t fx1 : op_1.fixed_indices) {
        double s = 0.0;
        if (d2 > 0) {
          const double* frow = mfa2 + fx1 * na2;
          const double* x2_row = x2.data() + u * d2;
          for (std::size_t v = 0; v < d2; ++v) s += x2_row[v] * frow[op_2.active_ao[v]];
        }
        if (nf2 > 0) {
          const double* y2_row = y2.data() + u * nf2;
          for (std::size_t f2 = 0; f2 < nf2; ++f2) {
            s += y2_row[f2] * cache.mat_ptr[op_2.fixed_indices[f2] * cache.n_ri + fx1];
          }
        }
        madj.bar_u_direct_occ[mu * n_occ + fx1] -= w2 * s;
      }
    }
  }
}

inline void pullback_mat_ri_fast(const std::vector<double>& mat, const RiMatAoCache& cache,
                                 const RiAoBasisCache& basis, const double* bar_red,
                                 const SmoothRiPairProj& proj, std::vector<double>& bar_mat,
                                 SmoothRiPairAdj& adj, RiMatAoAdj& madj,
                                 const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t no = proj.occ.n_orb, nv = proj.vir.n_orb, nc = proj.cabs.n_orb;
  const std::size_t n_ri = no + nv + nc;
  const std::size_t ro = proj.r_occ(), rv = proj.r_vir(), rc = proj.r_cabs(), r_ri = proj.r_ri();
  const SmoothProjectorOp* ops[3] = {&proj.occ, &proj.vir, &proj.cabs};
  std::vector<double>* ubs[3] = {&adj.u_bar_occ, &adj.u_bar_vir, &adj.u_bar_cabs};
  std::vector<double>* bws[3] = {&adj.bar_w_occ, &adj.bar_w_vir, &adj.bar_w_cabs};
  const std::size_t offs[3] = {0, no, no + nv};
  const std::size_t roffs[3] = {0, ro, ro + rv};
  const std::size_t rdims[3] = {ro, rv, rc};

  for (int bi = 0; bi < 3; ++bi) {
    for (int bj = 0; bj < 3; ++bj) {
      const auto& op_l = *ops[bi];
      const auto& op_r = *ops[bj];
      if (!madj.active || !cache.active || !op_l.has_ao_factor || !op_r.has_ao_factor) {
        pullback_mat_block(mat.data(), n_ri, offs[bi], offs[bj], bar_red, r_ri, roffs[bi],
                           roffs[bj], op_l, op_r, bar_mat.data(), *ubs[bi], *ubs[bj], plan,
                           work_acc);
        continue;
      }
      const std::size_t rl = rdims[bi], rr = rdims[bj];
      if (rl == 0 || rr == 0) continue;
      std::vector<double> br(rl * rr, 0.0);
      bool any_nz = false;
      for (std::size_t i = 0; i < rl; ++i) {
        const double* s = bar_red + (roffs[bi] + i) * r_ri + roffs[bj];
        double* d = br.data() + i * rr;
        for (std::size_t j = 0; j < rr; ++j) {
          d[j] = s[j];
          if (s[j] != 0.0) any_nz = true;
        }
      }
      if (!any_nz) continue;
      madj.touched = true;

      // 1. Accumulate bar_M in AO space: Q_l * (diag(lam_l) * br * diag(lam_r)) * Q_r^T.
      std::vector<double> b_lr(rl * rr, 0.0);
      for (std::size_t i = 0; i < rl; ++i) {
        for (std::size_t j = 0; j < rr; ++j) b_lr[i * rr + j] = op_l.lam[i] * br[i * rr + j] * op_r.lam[j];
      }
      const std::size_t dl = op_l.active_ao.size(), dr = op_r.active_ao.size();
      const std::size_t nfl = op_l.fixed_indices.size(), nfr = op_r.fixed_indices.size();
      const std::size_t na2 = basis.n_ao[bj], n_occ = basis.n_orb[0];
      if (dl > 0) {
        std::vector<double> tb(dl * rr, 0.0);
        tensor::cpu_gemm('N', 'N', dl, rr, rl, op_l.t_ao.data(), b_lr.data(), tb.data(), 1.0, 0.0,
                         plan);
        work_acc += 2 * dl * rr * rl;
        if (dr > 0) {
          std::vector<double> sub(dl * dr, 0.0);
          tensor::cpu_gemm('N', 'T', dl, dr, rr, tb.data(), op_r.t_ao.data(), sub.data(), 1.0, 0.0,
                           plan);
          work_acc += 2 * dl * dr * rr;
          double* dst_m = madj.bar_m_ao[bi][bj].data();
          for (std::size_t u = 0; u < dl; ++u) {
            double* drow = dst_m + op_l.active_ao[u] * na2;
            const double* srow = sub.data() + u * dr;
            for (std::size_t v = 0; v < dr; ++v) drow[op_r.active_ao[v]] += srow[v];
          }
        }
        if (nfr > 0) {
          std::vector<double> sub(dl * nfr, 0.0);
          tensor::cpu_gemm('N', 'T', dl, nfr, rr, tb.data(), op_r.t_fix.data(), sub.data(), 1.0,
                           0.0, plan);
          work_acc += 2 * dl * nfr * rr;
          double* dst_m = madj.bar_m_ao_fix[bi].data();
          for (std::size_t u = 0; u < dl; ++u) {
            double* drow = dst_m + op_l.active_ao[u] * n_occ;
            for (std::size_t f = 0; f < nfr; ++f) drow[op_r.fixed_indices[f]] += sub[u * nfr + f];
          }
        }
      }
      if (nfl > 0) {
        std::vector<double> fb(nfl * rr, 0.0);
        tensor::cpu_gemm('N', 'N', nfl, rr, rl, op_l.t_fix.data(), b_lr.data(), fb.data(), 1.0,
                         0.0, plan);
        work_acc += 2 * nfl * rr * rl;
        if (dr > 0) {
          std::vector<double> sub(nfl * dr, 0.0);
          tensor::cpu_gemm('N', 'T', nfl, dr, rr, fb.data(), op_r.t_ao.data(), sub.data(), 1.0, 0.0,
                           plan);
          work_acc += 2 * nfl * dr * rr;
          double* dst_m = madj.bar_m_fix_ao[bj].data();
          for (std::size_t f = 0; f < nfl; ++f) {
            double* drow = dst_m + op_l.fixed_indices[f] * na2;
            for (std::size_t v = 0; v < dr; ++v) drow[op_r.active_ao[v]] += sub[f * dr + v];
          }
        }
        if (nfr > 0) {
          std::vector<double> sub(nfl * nfr, 0.0);
          tensor::cpu_gemm('N', 'T', nfl, nfr, rr, fb.data(), op_r.t_fix.data(), sub.data(), 1.0,
                           0.0, plan);
          for (std::size_t fl = 0; fl < nfl; ++fl) {
            for (std::size_t fr = 0; fr < nfr; ++fr) {
              madj.bar_m_ff[op_l.fixed_indices[fl] * n_occ + op_r.fixed_indices[fr]] +=
                  sub[fl * nfr + fr];
            }
          }
        }
      }

      // 2. Pull back into M_l and M_r.
      pullback_mat_one_side_fast(bi, bj, cache, basis, op_l, op_r, br, *bws[bi], madj, plan,
                                 work_acc);
      std::vector<double> br_t(rr * rl, 0.0);
      for (std::size_t i = 0; i < rl; ++i) {
        for (std::size_t j = 0; j < rr; ++j) br_t[j * rl + i] = br[i * rr + j];
      }
      pullback_mat_one_side_fast(bj, bi, cache, basis, op_r, op_l, br_t, *bws[bj], madj, plan,
                                 work_acc);
    }
  }
}

inline void flush_ri_mat_ao_adj(const RiMatAoAdj& madj, const RiMatAoCache& cache,
                                const RiAoBasisCache& basis, std::vector<double>& bar_mat,
                                std::vector<double>& bar_u_occ, std::vector<double>& bar_u_vir,
                                std::vector<double>& bar_u_cabs,
                                const tensor::CpuLinalgPlan& plan) {
  if (!madj.active || !madj.touched) return;
  const std::size_t offs[3] = {0, basis.n_orb[0], basis.n_orb[0] + basis.n_orb[1]};
  std::vector<double>* bar_u[3] = {&bar_u_occ, &bar_u_vir, &bar_u_cabs};
  for (int b1 = 0; b1 < 3; ++b1) {
    const std::size_t na1 = basis.n_ao[b1], n1 = basis.n_orb[b1];
    if (na1 == 0 || n1 == 0) continue;
    tensor::cpu_gemm('N', 'N', na1, n1, na1, madj.bar_u_from_u[b1].data(), basis.u_ptr[b1],
                     bar_u[b1]->data(), 1.0, 1.0, plan);
    if (basis.n_orb[0] > 0) {
      std::vector<double> m_occ_b1(basis.n_orb[0] * n1, 0.0);
      for (std::size_t o = 0; o < basis.n_orb[0]; ++o) {
        std::copy_n(cache.mat_ptr + o * cache.n_ri + offs[b1], n1, m_occ_b1.data() + o * n1);
      }
      tensor::cpu_gemm('N', 'N', na1, n1, basis.n_orb[0], madj.bar_u_from_mfix[b1].data(),
                       m_occ_b1.data(), bar_u[b1]->data(), 1.0, 1.0, plan);
    }
    for (int b2 = 0; b2 < 3; ++b2) {
      const std::size_t na2 = basis.n_ao[b2], n2 = basis.n_orb[b2];
      if (na2 == 0 || n2 == 0) continue;
      tensor::cpu_gemm('N', 'N', na1, n1, na2, madj.bar_u_from_um[b1][b2].data(),
                       cache.u_m[b2][b1].data(), bar_u[b1]->data(), 1.0, 1.0, plan);
      std::vector<double> tmp(na1 * n2, 0.0), bm(n1 * n2, 0.0);
      tensor::cpu_gemm('N', 'N', na1, n2, na2, madj.bar_m_ao[b1][b2].data(), basis.u_ptr[b2],
                       tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n1, n2, na1, basis.u_ptr[b1], tmp.data(), bm.data(), 1.0, 0.0,
                       plan);
      for (std::size_t i = 0; i < n1; ++i) {
        double* dst = bar_mat.data() + (offs[b1] + i) * cache.n_ri + offs[b2];
        const double* s = bm.data() + i * n2;
        for (std::size_t j = 0; j < n2; ++j) dst[j] += s[j];
      }
    }
    if (basis.n_orb[0] > 0) {
      std::vector<double> bm_fa(basis.n_orb[0] * n1, 0.0);
      tensor::cpu_gemm('N', 'N', basis.n_orb[0], n1, na1, madj.bar_m_fix_ao[b1].data(),
                       basis.u_ptr[b1], bm_fa.data(), 1.0, 0.0, plan);
      for (std::size_t o = 0; o < basis.n_orb[0]; ++o) {
        double* dst = bar_mat.data() + o * cache.n_ri + offs[b1];
        const double* s = bm_fa.data() + o * n1;
        for (std::size_t j = 0; j < n1; ++j) dst[j] += s[j];
      }
      std::vector<double> bm_af(n1 * basis.n_orb[0], 0.0);
      tensor::cpu_gemm('T', 'N', n1, basis.n_orb[0], na1, basis.u_ptr[b1],
                       madj.bar_m_ao_fix[b1].data(), bm_af.data(), 1.0, 0.0, plan);
      for (std::size_t i = 0; i < n1; ++i) {
        double* dst = bar_mat.data() + (offs[b1] + i) * cache.n_ri;
        const double* s = bm_af.data() + i * basis.n_orb[0];
        for (std::size_t o = 0; o < basis.n_orb[0]; ++o) dst[o] += s[o];
      }
    }
  }
  for (std::size_t o1 = 0; o1 < basis.n_orb[0]; ++o1) {
    for (std::size_t o2 = 0; o2 < basis.n_orb[0]; ++o2) {
      bar_mat[o1 * cache.n_ri + o2] += madj.bar_m_ff[o1 * basis.n_orb[0] + o2];
    }
  }
  for (std::size_t k = 0; k < madj.bar_u_direct_occ.size(); ++k) {
    bar_u_occ[k] += madj.bar_u_direct_occ[k];
  }
}

/** Per-active-orbital AO-contracted 3-center RI slice cache (`XU[i][fam][blk] = X * U^T`).
 * Families: 0=fit, 1=raw_coul, 2=raw_f12, 3=raw_f12_sq, 4=raw_f12_over, 5=raw_comm. */
struct RiSliceAoCache {
  static constexpr std::size_t kNumFamilies = 6;
  bool active{false};
  std::size_t n_act{0};
  std::size_t n_aux{0};
  std::size_t n_ri{0};
  std::vector<std::size_t> active_occ;
  std::vector<std::vector<std::size_t>> aux_union;       // [n_act][m_u]
  std::vector<std::vector<int>> aux_to_loc;              // [n_act][n_aux]
  std::vector<std::vector<std::size_t>> ao_union[3];     // [blk][n_act][d_u]
  std::vector<std::vector<int>> ao_to_loc[3];            // [blk][n_act][n_ao[blk]]
  // xu[i_act * kNumFamilies + fam][blk]: [m_u, d_u]
  std::vector<std::vector<double>> xu[3];
  bool family_present[kNumFamilies]{false, false, false, false, false, false};
};

inline RiSliceAoCache build_ri_slice_ao_cache(
    std::size_t n_act, std::size_t n_aux, const std::vector<std::size_t>& active_occ,
    const std::vector<std::vector<std::size_t>>& aux_unions,
    const std::vector<std::vector<std::size_t>>& obs_ao_unions,
    const std::vector<std::vector<std::size_t>>& ri_ao_unions,
    const RiAoBasisCache& basis, const std::vector<std::vector<double>>* fam_ptrs[6],
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  RiSliceAoCache c{};
  if (!basis.active || n_act == 0) return c;
  c.active = true;
  c.n_act = n_act;
  c.n_aux = n_aux;
  c.n_ri = basis.n_orb[0] + basis.n_orb[1] + basis.n_orb[2];
  c.active_occ = active_occ;
  c.aux_union = aux_unions;
  c.aux_to_loc.assign(n_act, std::vector<int>(n_aux, -1));
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t loc = 0; loc < c.aux_union[i].size(); ++loc) {
      c.aux_to_loc[i][c.aux_union[i][loc]] = static_cast<int>(loc);
    }
  }
  c.ao_union[0] = obs_ao_unions;
  c.ao_union[1] = obs_ao_unions;
  c.ao_union[2] = ri_ao_unions;
  for (int b = 0; b < 3; ++b) {
    c.ao_to_loc[b].assign(n_act, std::vector<int>(basis.n_ao[b], -1));
    c.xu[b].resize(n_act * RiSliceAoCache::kNumFamilies);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t loc = 0; loc < c.ao_union[b][i].size(); ++loc) {
        c.ao_to_loc[b][i][c.ao_union[b][i][loc]] = static_cast<int>(loc);
      }
    }
  }
  const std::size_t offs[3] = {0, basis.n_orb[0], basis.n_orb[0] + basis.n_orb[1]};
  for (std::size_t fam = 0; fam < RiSliceAoCache::kNumFamilies; ++fam) {
    c.family_present[fam] = (fam_ptrs[fam] != nullptr && !fam_ptrs[fam]->empty());
    if (!c.family_present[fam]) continue;
    for (std::size_t i = 0; i < n_act; ++i) {
      const std::size_t m_u = c.aux_union[i].size();
      if (m_u == 0) continue;
      const auto& x_full = (*fam_ptrs[fam])[active_occ[i]];
      if (x_full.empty()) continue;
      for (int b = 0; b < 3; ++b) {
        const std::size_t d_u = c.ao_union[b][i].size();
        const std::size_t n_o = basis.n_orb[b];
        if (d_u == 0 || n_o == 0) continue;
        std::vector<double> x_sub(m_u * n_o, 0.0), u_sub(d_u * n_o, 0.0);
        for (std::size_t p = 0; p < m_u; ++p) {
          std::copy_n(x_full.data() + c.aux_union[i][p] * c.n_ri + offs[b], n_o,
                      x_sub.data() + p * n_o);
        }
        for (std::size_t u = 0; u < d_u; ++u) {
          std::copy_n(basis.u_ptr[b] + c.ao_union[b][i][u] * n_o, n_o, u_sub.data() + u * n_o);
        }
        auto& dst = c.xu[b][i * RiSliceAoCache::kNumFamilies + fam];
        dst.assign(m_u * d_u, 0.0);
        tensor::cpu_gemm('N', 'T', m_u, d_u, n_o, x_sub.data(), u_sub.data(), dst.data(), 1.0, 0.0,
                         plan);
        work_acc += 2 * m_u * d_u * n_o;
      }
    }
  }
  return c;
}

/** Cached O(1)-ux version of pullback_slice_right_block_perp reading precomputed X * U^T from
 * RiSliceAoCache instead of contracting [d, n] * [n, m] per pair. */
inline void pullback_slice_right_block_perp_cached(
    std::size_t i_act, std::size_t fam, int blk_b, const std::vector<std::size_t>& active_aux,
    bool use_global_fit, const RiSliceAoCache& scache, const double* fallback_src, std::size_t m,
    std::size_t src_ld, std::size_t col_off, const double* a_m, const double* b_n,
    std::size_t k_rank, const SmoothProjectorOp& op, std::vector<double>& u_bar_m,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t n = op.n_orb;
  const std::size_t d = op.active_ao.size();
  if (op.use_global || m == 0 || k_rank == 0 || n == 0 || d == 0) return;
  const bool cache_ok =
      scache.active && scache.family_present[fam] && !scache.aux_union[i_act].empty();
  if (!cache_ok) {
    pullback_slice_right_block_perp(fallback_src, m, src_ld, col_off, a_m, b_n, k_rank, op, u_bar_m,
                                    plan, work_acc);
    return;
  }
  const auto& xu = scache.xu[blk_b][i_act * RiSliceAoCache::kNumFamilies + fam];
  const std::size_t d_u = scache.ao_union[blk_b][i_act].size();
  std::vector<double> ux(d * m, 0.0);
  for (std::size_t u = 0; u < d; ++u) {
    const std::size_t loc_u =
        static_cast<std::size_t>(scache.ao_to_loc[blk_b][i_act][op.active_ao[u]]);
    double* urow = ux.data() + u * m;
    for (std::size_t p = 0; p < m; ++p) {
      const std::size_t aux_idx = use_global_fit ? p : active_aux[p];
      const std::size_t loc_p = static_cast<std::size_t>(scache.aux_to_loc[i_act][aux_idx]);
      urow[p] = xu[loc_p * d_u + loc_u];
    }
  }
  std::vector<double> uxa(d * k_rank, 0.0);
  tensor::cpu_gemm('N', 'N', d, k_rank, m, ux.data(), a_m, uxa.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', d, n, k_rank, uxa.data(), b_n, u_bar_m.data(), 0.5, 1.0, plan);
  work_acc += 2 * (d * k_rank * m + d * n * k_rank);
}

inline std::vector<double> project_slice_right_ri_fast(
    std::size_t i_act, std::size_t fam, const std::vector<double>& x_full,
    const std::vector<std::size_t>& active_aux, bool use_global_fit, const SmoothRiPairProj& proj,
    const RiSliceAoCache& scache, const RiAoBasisCache& basis, const tensor::CpuLinalgPlan& plan,
    std::size_t& work_acc) {
  const std::size_t m_fit = use_global_fit ? scache.n_aux : active_aux.size();
  const std::size_t ro = proj.r_occ(), rv = proj.r_vir(), rc = proj.r_cabs();
  const std::size_t r_ri = ro + rv + rc;
  std::vector<double> dst(m_fit * r_ri, 0.0);
  if (m_fit == 0 || r_ri == 0) return dst;
  const SmoothProjectorOp* ops[3] = {&proj.occ, &proj.vir, &proj.cabs};
  const std::size_t offs[3] = {0, basis.n_orb[0], basis.n_orb[0] + basis.n_orb[1]};
  const std::size_t roffs[3] = {0, ro, ro + rv};
  const std::size_t rdims[3] = {ro, rv, rc};
  const bool cache_ok = scache.active && scache.family_present[fam] &&
                        !scache.aux_union[i_act].empty();
  std::vector<std::size_t> loc_p;
  if (cache_ok) {
    loc_p.resize(m_fit);
    for (std::size_t q = 0; q < m_fit; ++q) {
      const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
      loc_p[q] = static_cast<std::size_t>(scache.aux_to_loc[i_act][aux_idx]);
    }
  }
  for (int b = 0; b < 3; ++b) {
    const auto& op = *ops[b];
    const std::size_t rb = rdims[b];
    if (rb == 0) continue;
    std::vector<double> out_b;
    if (cache_ok && op.has_ao_factor && !scache.xu[b][i_act * RiSliceAoCache::kNumFamilies + fam].empty()) {
      const std::size_t d = op.active_ao.size();
      const std::size_t d_u = scache.ao_union[b][i_act].size();
      const double* xu_src = scache.xu[b][i_act * RiSliceAoCache::kNumFamilies + fam].data();
      out_b.assign(m_fit * rb, 0.0);
      if (d > 0) {
        std::vector<double> xu_sub(m_fit * d, 0.0);
        std::vector<std::size_t> loc_mu(d);
        for (std::size_t u = 0; u < d; ++u) {
          loc_mu[u] = static_cast<std::size_t>(scache.ao_to_loc[b][i_act][op.active_ao[u]]);
        }
        for (std::size_t q = 0; q < m_fit; ++q) {
          const double* srow = xu_src + loc_p[q] * d_u;
          double* drow = xu_sub.data() + q * d;
          for (std::size_t u = 0; u < d; ++u) drow[u] = srow[loc_mu[u]];
        }
        tensor::cpu_gemm('N', 'N', m_fit, rb, d, xu_sub.data(), op.t_ao.data(), out_b.data(), 1.0,
                         0.0, plan);
        work_acc += 2 * m_fit * rb * d;
      }
      const std::size_t nf = op.fixed_indices.size();
      if (nf > 0) {
        std::vector<double> x_fix(m_fit * nf, 0.0);
        for (std::size_t q = 0; q < m_fit; ++q) {
          const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
          const double* xrow = x_full.data() + aux_idx * scache.n_ri + offs[b];
          for (std::size_t f = 0; f < nf; ++f) x_fix[q * nf + f] = xrow[op.fixed_indices[f]];
        }
        tensor::cpu_gemm('N', 'N', m_fit, rb, nf, x_fix.data(), op.t_fix.data(), out_b.data(), 1.0,
                         1.0, plan);
        work_acc += 2 * m_fit * rb * nf;
      }
      for (std::size_t q = 0; q < m_fit; ++q) {
        double* row = out_b.data() + q * rb;
        for (std::size_t k = 0; k < rb; ++k) row[k] *= op.lam[k];
      }
    } else {
      // Fallback for small systems (d >= n_orb) or use_global.
      std::vector<double> x_sub(m_fit * op.n_orb, 0.0);
      for (std::size_t q = 0; q < m_fit; ++q) {
        const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
        std::copy_n(x_full.data() + aux_idx * scache.n_ri + offs[b], op.n_orb,
                    x_sub.data() + q * op.n_orb);
      }
      out_b = project_slice_right_block(x_sub.data(), m_fit, op.n_orb, 0, op, plan, work_acc);
    }
    for (std::size_t q = 0; q < m_fit; ++q) {
      std::copy_n(out_b.data() + q * rb, rb, dst.data() + q * r_ri + roffs[b]);
    }
  }
  return dst;
}

/** Deferred per-orbital AO-space reverse-mode accumulator for `pullback_slice_right_ri_fast`. */
struct RiSliceAoAdj {
  bool active{false};
  bool touched{false};
  std::vector<double> bar_u_from_u[3];     // [n_ao[b], n_ao[b]]
  std::vector<double> bar_u_direct_occ;    // [n_obs_ao, n_occ]
  std::vector<std::vector<double>> bar_xu[3];       // [i_act * 6 + fam]: [m_u, d_u]
  std::vector<std::vector<double>> bar_u_from_x[3]; // [i_act * 6 + fam]: [d_u, m_u]
  std::vector<unsigned char> slot_touched[3];

  RiSliceAoAdj(const RiSliceAoCache& scache, const RiAoBasisCache& basis)
      : active(scache.active && basis.active) {
    if (!active) return;
    const std::size_t n_slots = scache.n_act * RiSliceAoCache::kNumFamilies;
    for (int b = 0; b < 3; ++b) {
      bar_u_from_u[b].assign(basis.n_ao[b] * basis.n_ao[b], 0.0);
      bar_xu[b].resize(n_slots);
      bar_u_from_x[b].resize(n_slots);
      slot_touched[b].assign(n_slots, 0);
    }
    bar_u_direct_occ.assign(basis.n_ao[0] * basis.n_orb[0], 0.0);
  }
};

inline void pullback_slice_right_ri_fast(
    std::size_t i_act, std::size_t fam, const std::vector<double>& x_full,
    const std::vector<double>& bar_red, const std::vector<std::size_t>& active_aux,
    bool use_global_fit, const SmoothRiPairProj& proj, const RiSliceAoCache& scache,
    const RiAoBasisCache& basis, std::vector<double>& acc_full, SmoothRiPairAdj& adj,
    RiSliceAoAdj& sadj, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  if (bar_red.empty()) return;
  if (!std::any_of(bar_red.begin(), bar_red.end(), [](double v) { return v != 0.0; })) return;
  const std::size_t m_fit = use_global_fit ? scache.n_aux : active_aux.size();
  const std::size_t ro = proj.r_occ(), rv = proj.r_vir(), rc = proj.r_cabs(), r_ri = proj.r_ri();
  if (m_fit == 0 || r_ri == 0) return;

  const SmoothProjectorOp* ops[3] = {&proj.occ, &proj.vir, &proj.cabs};
  std::vector<double>* ubs[3] = {&adj.u_bar_occ, &adj.u_bar_vir, &adj.u_bar_cabs};
  std::vector<double>* bws[3] = {&adj.bar_w_occ, &adj.bar_w_vir, &adj.bar_w_cabs};
  const std::size_t offs[3] = {0, basis.n_orb[0], basis.n_orb[0] + basis.n_orb[1]};
  const std::size_t roffs[3] = {0, ro, ro + rv};
  const std::size_t rdims[3] = {ro, rv, rc};
  const std::size_t n_occ = basis.n_orb[0];
  const double* u0 = basis.u_ptr[0];
  const std::size_t slot = i_act * RiSliceAoCache::kNumFamilies + fam;
  const bool cache_ok = sadj.active && scache.active && scache.family_present[fam] &&
                        !scache.aux_union[i_act].empty();
  std::vector<std::size_t> loc_p;
  if (cache_ok) {
    loc_p.resize(m_fit);
    for (std::size_t q = 0; q < m_fit; ++q) {
      const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
      loc_p[q] = static_cast<std::size_t>(scache.aux_to_loc[i_act][aux_idx]);
    }
  }

  for (int b = 0; b < 3; ++b) {
    const auto& op = *ops[b];
    const std::size_t rb = rdims[b];
    if (rb == 0 || op.n_orb == 0) continue;
    if (!cache_ok || !op.has_ao_factor || scache.xu[b][slot].empty()) {
      std::vector<double> x_sub(m_fit * op.n_orb, 0.0), bx_sub(m_fit * op.n_orb, 0.0);
      for (std::size_t q = 0; q < m_fit; ++q) {
        const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
        std::copy_n(x_full.data() + aux_idx * scache.n_ri + offs[b], op.n_orb,
                    x_sub.data() + q * op.n_orb);
      }
      pullback_slice_right_block(x_sub.data(), m_fit, op.n_orb, 0, bar_red.data(), r_ri, roffs[b],
                                 op, bx_sub.data(), op.n_orb, 0, *ubs[b], plan, work_acc);
      if (acc_full.empty()) acc_full.assign(scache.n_aux * scache.n_ri, 0.0);
      for (std::size_t q = 0; q < m_fit; ++q) {
        const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
        double* dst = acc_full.data() + aux_idx * scache.n_ri + offs[b];
        const double* src = bx_sub.data() + q * op.n_orb;
        for (std::size_t k = 0; k < op.n_orb; ++k) dst[k] += src[k];
      }
      continue;
    }

    sadj.touched = true;
    const std::size_t d = op.active_ao.size();
    const std::size_t nf = op.fixed_indices.size();
    const std::size_t m_u = scache.aux_union[i_act].size();
    const std::size_t d_u = scache.ao_union[b][i_act].size();
    if (!sadj.slot_touched[b][slot]) {
      sadj.bar_xu[b][slot].assign(m_u * d_u, 0.0);
      sadj.bar_u_from_x[b][slot].assign(d_u * m_u, 0.0);
      sadj.slot_touched[b][slot] = 1;
    }

    std::vector<double> by(m_fit * rb, 0.0), by_lam(m_fit * rb, 0.0);
    bool any_b = false;
    for (std::size_t q = 0; q < m_fit; ++q) {
      const double* s = bar_red.data() + q * r_ri + roffs[b];
      double* d0 = by.data() + q * rb;
      double* d1 = by_lam.data() + q * rb;
      for (std::size_t k = 0; k < rb; ++k) {
        d0[k] = s[k];
        d1[k] = s[k] * op.lam[k];
        if (s[k] != 0.0) any_b = true;
      }
    }
    if (!any_b) continue;

    std::vector<std::size_t> loc_mu(d);
    for (std::size_t u = 0; u < d; ++u) {
      loc_mu[u] = static_cast<std::size_t>(scache.ao_to_loc[b][i_act][op.active_ao[u]]);
    }

    // 1. bar_x += (by_lam * T_ao^T) * U_act + (by_lam * T_fix^T) * E_fix^T.
    if (d > 0) {
      std::vector<double> bxu_sub(m_fit * d, 0.0);
      tensor::cpu_gemm('N', 'T', m_fit, d, rb, by_lam.data(), op.t_ao.data(), bxu_sub.data(), 1.0,
                       0.0, plan);
      work_acc += 2 * m_fit * d * rb;
      double* dst_bxu = sadj.bar_xu[b][slot].data();
      for (std::size_t q = 0; q < m_fit; ++q) {
        double* drow = dst_bxu + loc_p[q] * d_u;
        const double* srow = bxu_sub.data() + q * d;
        for (std::size_t u = 0; u < d; ++u) drow[loc_mu[u]] += srow[u];
      }
    }
    if (nf > 0) {
      std::vector<double> bxf(m_fit * nf, 0.0);
      tensor::cpu_gemm('N', 'T', m_fit, nf, rb, by_lam.data(), op.t_fix.data(), bxf.data(), 1.0,
                       0.0, plan);
      work_acc += 2 * m_fit * nf * rb;
      if (acc_full.empty()) acc_full.assign(scache.n_aux * scache.n_ri, 0.0);
      for (std::size_t q = 0; q < m_fit; ++q) {
        const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
        double* drow = acc_full.data() + aux_idx * scache.n_ri + offs[b];
        for (std::size_t f = 0; f < nf; ++f) drow[op.fixed_indices[f]] += bxf[q * nf + f];
      }
    }
    if (d == 0) continue;

    // Gather X_fix [m_fit, nf] and UX [d, m_fit] = u_act * X_sub^T.
    std::vector<double> x_fix(m_fit * nf, 0.0);
    if (nf > 0) {
      for (std::size_t q = 0; q < m_fit; ++q) {
        const std::size_t aux_idx = use_global_fit ? q : active_aux[q];
        const double* xrow = x_full.data() + aux_idx * scache.n_ri + offs[b];
        for (std::size_t f = 0; f < nf; ++f) x_fix[q * nf + f] = xrow[op.fixed_indices[f]];
      }
    }
    std::vector<double> ux(d * m_fit, 0.0);
    const double* xu_src = scache.xu[b][slot].data();
    for (std::size_t q = 0; q < m_fit; ++q) {
      const double* srow = xu_src + loc_p[q] * d_u;
      for (std::size_t u = 0; u < d; ++u) {
        double val = srow[loc_mu[u]];
        if (nf > 0) {
          const std::size_t mu = op.active_ao[u];
          for (std::size_t f = 0; f < nf; ++f) {
            val -= u0[mu * n_occ + op.fixed_indices[f]] * x_fix[q * nf + f];
          }
        }
        ux[u * m_fit + q] = val;
      }
    }

    // 2. Term 1: C1 [d, r] = UX * by; X1 [d, d] = 0.5 * C1 * T_ao^T.
    std::vector<double> c1(d * rb, 0.0), x1(d * d, 0.0);
    tensor::cpu_gemm('N', 'N', d, rb, m_fit, ux.data(), by.data(), c1.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', d, d, rb, c1.data(), op.t_ao.data(), x1.data(), 0.5, 0.0, plan);
    work_acc += 2 * (d * rb * m_fit + d * d * rb);
    const std::size_t na = basis.n_ao[b];
    double* buu = sadj.bar_u_from_u[b].data();
    auto& bw_vec = *bws[b];
    for (std::size_t u = 0; u < d; ++u) {
      const std::size_t mu = op.active_ao[u];
      const double w2 = 2.0 * op.w_act[u];
      double bw = 0.0;
      double* buu_row = buu + mu * na;
      const double* x1_row = x1.data() + u * d;
      for (std::size_t v = 0; v < d; ++v) {
        const double xv = x1_row[v];
        bw += xv * op.g0_ao[v * d + u];
        buu_row[op.active_ao[v]] += w2 * xv;
      }
      bw_vec[u] += bw;
      if (nf > 0) {
        for (std::size_t fx : op.fixed_indices) {
          double s = 0.0;
          for (std::size_t v = 0; v < d; ++v) s += x1_row[v] * u0[op.active_ao[v] * n_occ + fx];
          sadj.bar_u_direct_occ[mu * n_occ + fx] -= w2 * s;
        }
      }
    }

    // 3. Term 2: Z2 [d, m_fit] = 0.5 * u_q * by^T.
    std::vector<double> z2(d * m_fit, 0.0);
    tensor::cpu_gemm('N', 'T', d, m_fit, rb, op.u_q.data(), by.data(), z2.data(), 0.5, 0.0, plan);
    work_acc += 2 * d * m_fit * rb;
    double* bux_dst = sadj.bar_u_from_x[b][slot].data();
    for (std::size_t u = 0; u < d; ++u) {
      const std::size_t mu = op.active_ao[u];
      const double w2 = 2.0 * op.w_act[u];
      double bw = 0.0;
      double* bux_row = bux_dst + loc_mu[u] * m_u;
      const double* z2_row = z2.data() + u * m_fit;
      const double* ux_row = ux.data() + u * m_fit;
      for (std::size_t q = 0; q < m_fit; ++q) {
        const double zv = z2_row[q];
        bw += zv * ux_row[q];
        bux_row[loc_p[q]] += w2 * zv;
      }
      bw_vec[u] += bw;
      if (nf > 0) {
        for (std::size_t f = 0; f < nf; ++f) {
          const std::size_t fx = op.fixed_indices[f];
          double s = 0.0;
          for (std::size_t q = 0; q < m_fit; ++q) s += z2_row[q] * x_fix[q * nf + f];
          sadj.bar_u_direct_occ[mu * n_occ + fx] -= w2 * s;
        }
      }
    }
  }
}

inline void flush_ri_slice_ao_adj(const RiSliceAoAdj& sadj, const RiSliceAoCache& scache,
                                  const RiAoBasisCache& basis,
                                  const std::vector<std::vector<double>>* fam_ptrs[6],
                                  std::vector<std::vector<double>>* acc_fam_ptrs[6],
                                  std::vector<double>& bar_u_occ, std::vector<double>& bar_u_vir,
                                  std::vector<double>& bar_u_cabs,
                                  const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  if (!sadj.active || !sadj.touched) return;
  const std::size_t offs[3] = {0, basis.n_orb[0], basis.n_orb[0] + basis.n_orb[1]};
  std::vector<double>* bar_u[3] = {&bar_u_occ, &bar_u_vir, &bar_u_cabs};
  for (int b = 0; b < 3; ++b) {
    const std::size_t na = basis.n_ao[b], n_o = basis.n_orb[b];
    if (na > 0 && n_o > 0) {
      tensor::cpu_gemm('N', 'N', na, n_o, na, sadj.bar_u_from_u[b].data(), basis.u_ptr[b],
                       bar_u[b]->data(), 1.0, 1.0, plan);
    }
    for (std::size_t i = 0; i < scache.n_act; ++i) {
      const std::size_t m_u = scache.aux_union[i].size();
      const std::size_t d_u = scache.ao_union[b][i].size();
      if (m_u == 0 || d_u == 0 || n_o == 0) continue;
      const std::size_t i_full = scache.active_occ[i];
      std::vector<double> u_sub;
      for (std::size_t fam = 0; fam < RiSliceAoCache::kNumFamilies; ++fam) {
        const std::size_t slot = i * RiSliceAoCache::kNumFamilies + fam;
        if (!sadj.slot_touched[b][slot]) continue;
        if (u_sub.empty()) {
          u_sub.assign(d_u * n_o, 0.0);
          for (std::size_t u = 0; u < d_u; ++u) {
            std::copy_n(basis.u_ptr[b] + scache.ao_union[b][i][u] * n_o, n_o,
                        u_sub.data() + u * n_o);
          }
        }
        // 1. acc_full[aux_u, blk_b] += bar_xu * u_sub
        if (acc_fam_ptrs[fam] != nullptr) {
          auto& dst_full = (*acc_fam_ptrs[fam])[i_full];
          if (dst_full.empty()) dst_full.assign(scache.n_aux * scache.n_ri, 0.0);
          std::vector<double> bx_sub(m_u * n_o, 0.0);
          tensor::cpu_gemm('N', 'N', m_u, n_o, d_u, sadj.bar_xu[b][slot].data(), u_sub.data(),
                           bx_sub.data(), 1.0, 0.0, plan);
          work_acc += 2 * m_u * n_o * d_u;
          for (std::size_t p = 0; p < m_u; ++p) {
            double* drow = dst_full.data() + scache.aux_union[i][p] * scache.n_ri + offs[b];
            const double* srow = bx_sub.data() + p * n_o;
            for (std::size_t k = 0; k < n_o; ++k) drow[k] += srow[k];
          }
        }
        // 2. bar_u[b][ao_u, :] += bar_u_from_x * X[i_full][aux_u, blk_b]
        if (fam_ptrs[fam] != nullptr && !(*fam_ptrs[fam])[i_full].empty()) {
          const auto& x_full = (*fam_ptrs[fam])[i_full];
          std::vector<double> x_sub(m_u * n_o, 0.0), bu_sub(d_u * n_o, 0.0);
          for (std::size_t p = 0; p < m_u; ++p) {
            std::copy_n(x_full.data() + scache.aux_union[i][p] * scache.n_ri + offs[b], n_o,
                        x_sub.data() + p * n_o);
          }
          tensor::cpu_gemm('N', 'N', d_u, n_o, m_u, sadj.bar_u_from_x[b][slot].data(),
                           x_sub.data(), bu_sub.data(), 1.0, 0.0, plan);
          work_acc += 2 * d_u * n_o * m_u;
          for (std::size_t u = 0; u < d_u; ++u) {
            double* drow = bar_u[b]->data() + scache.ao_union[b][i][u] * n_o;
            const double* srow = bu_sub.data() + u * n_o;
            for (std::size_t k = 0; k < n_o; ++k) drow[k] += srow[k];
          }
        }
      }
    }
  }
  for (std::size_t k = 0; k < sadj.bar_u_direct_occ.size(); ++k) {
    bar_u_occ[k] += sadj.bar_u_direct_occ[k];
  }
}

}  // namespace generativeqc::local_cc::f12_proj_detail
