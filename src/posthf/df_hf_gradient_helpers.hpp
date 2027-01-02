#ifndef GENERATIVEQC_POSTHF_DF_HF_GRADIENT_HELPERS_HPP
#define GENERATIVEQC_POSTHF_DF_HF_GRADIENT_HELPERS_HPP

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "integrals/s_integrals.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::posthf::detail {

/**
 * Build a boolean mask of retained Coulomb metric eigenmodes from an explicit index list.
 */
inline std::vector<bool> make_metric_kept_mask(std::size_t naux,
                                               const std::vector<std::size_t>& j_kept) {
  std::vector<bool> is_kept(naux, false);
  for (std::size_t k : j_kept) {
    if (k < naux) {
      is_kept[k] = true;
    }
  }
  return is_kept;
}

/**
 * Build a boolean mask of retained Coulomb metric eigenmodes from an eigenvalue cutoff `j_cut`
 * (`lambda_k > j_cut`).
 */
inline std::vector<bool> make_metric_kept_mask(std::size_t naux,
                                               const tensor::CpuSymmetricEigenResult& j_eig,
                                               double j_cut) {
  std::vector<bool> is_kept(naux, false);
  for (std::size_t k = 0; k < naux; ++k) {
    is_kept[k] = (j_eig.values[k] > j_cut);
  }
  return is_kept;
}

/**
 * Exact Daleckii-Krein reverse-mode pullback for the truncated spectral metric inverse
 *
 *   J^+ = sum_{k in kept} (1 / lambda_k) u_k u_k^T
 *
 * Given an arbitrary cotangent matrix `bar_j_inv` (`dE = Tr(bar_j_inv * d(J^+))`) of shape
 * `[naux, naux]`, symmetrizes `bar_j_inv`, rotates into the eigenbasis `U` of `J`, applies the
 * exact Daleckii-Krein divided-difference multipliers across both retained-retained and
 * retained-discarded eigenmode pairs:
 *
 *   - kept(p), kept(q):       -1 / (lambda_p * lambda_q)
 *   - kept(p), discarded(q):  +1 / (lambda_p * (lambda_p - lambda_q))
 *   - discarded(p), kept(q):  +1 / (lambda_q * (lambda_q - lambda_p))
 *   - discarded(p), disc.(q):  0
 *
 * and rotates back to return the symmetric cotangent `bar_J` (`dE = Tr(bar_J * dJ)`).
 */
inline std::vector<double> pullback_truncated_metric_inverse(
    std::size_t naux, const tensor::CpuSymmetricEigenResult& j_eig,
    const std::vector<bool>& is_kept, const std::vector<double>& bar_j_inv,
    const tensor::CpuLinalgPlan& plan) {
  if (naux == 0) {
    return {};
  }
  std::vector<double> bar_sym(naux * naux, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = 0; q < naux; ++q) {
      bar_sym[p * naux + q] = 0.5 * (bar_j_inv[p * naux + q] + bar_j_inv[q * naux + p]);
    }
  }
  std::vector<double> tmp(naux * naux, 0.0);
  std::vector<double> g_eig(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'N', naux, naux, naux, bar_sym.data(), j_eig.vectors.data(), tmp.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', naux, naux, naux, j_eig.vectors.data(), tmp.data(), g_eig.data(), 1.0,
                   0.0, plan);
  for (std::size_t p = 0; p < naux; ++p) {
    const double lp = j_eig.values[p];
    const bool kp = is_kept[p];
    for (std::size_t q = 0; q < naux; ++q) {
      const double lq = j_eig.values[q];
      const bool kq = is_kept[q];
      double mult = 0.0;
      if (kp && kq) {
        mult = -1.0 / (lp * lq);
      } else if (kp && !kq) {
        mult = 1.0 / (lp * (lp - lq));
      } else if (!kp && kq) {
        mult = 1.0 / (lq * (lq - lp));
      }
      g_eig[p * naux + q] *= mult;
    }
  }
  std::vector<double> bar_j(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'N', naux, naux, naux, j_eig.vectors.data(), g_eig.data(), tmp.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', naux, naux, naux, tmp.data(), j_eig.vectors.data(), bar_j.data(), 1.0,
                   0.0, plan);
  return bar_j;
}

/** Convenience overload building the kept-mode mask from an explicit retained index list. */
inline std::vector<double> pullback_truncated_metric_inverse(
    std::size_t naux, const tensor::CpuSymmetricEigenResult& j_eig,
    const std::vector<std::size_t>& j_kept, const std::vector<double>& bar_j_inv,
    const tensor::CpuLinalgPlan& plan) {
  return pullback_truncated_metric_inverse(naux, j_eig, make_metric_kept_mask(naux, j_kept),
                                           bar_j_inv, plan);
}

/** Convenience overload building the kept-mode mask from an eigenvalue threshold `j_cut`. */
inline std::vector<double> pullback_truncated_metric_inverse(
    std::size_t naux, const tensor::CpuSymmetricEigenResult& j_eig, double j_cut,
    const std::vector<double>& bar_j_inv, const tensor::CpuLinalgPlan& plan) {
  return pullback_truncated_metric_inverse(naux, j_eig, make_metric_kept_mask(naux, j_eig, j_cut),
                                           bar_j_inv, plan);
}

/**
 * Non-owning view of DF-HF reference integral, metric, and eigensystem buffers shared across
 * RHF and UHF analytic force and skeleton-Fock gradient contractions.
 */
struct DfHfIntegralContext {
  std::size_t nbf{0};
  std::size_t n_mo{0};
  std::size_t naux{0};
  const integrals::IntegralData* one_e{nullptr};
  const integrals::DensityFittingIntegralData* df{nullptr};
  const std::vector<double>* j_inv{nullptr};
  const tensor::CpuSymmetricEigenResult* j_eig{nullptr};
  std::vector<bool> j_is_kept;
  bool j_truncated{false};
};

/**
 * Single spin-channel descriptor for analytic DF-HF nuclear forces (-dE_HF/dR).
 *
 * Spin-channel weighting convention:
 *   - Closed-shell RHF passes 1 channel with `spin_weight = 2.0`:
 *       P_tot = 2 D_0,  W_tot = 2 W_0,
 *       E_2e = 0.5 * v(P_tot)^T J^+ v(P_tot) - (2.0 / 2) * sum_{i,j} M_oo^T J^+ M_oo.
 *   - Unrestricted UHF passes 2 channels (alpha, beta), each with `spin_weight = 1.0`:
 *       P_tot = D_a + D_b,  W_tot = W_a + W_b,
 *       E_2e = 0.5 * v(P_tot)^T J^+ v(P_tot)
 *            - 0.5 * sum_{s in {a,b}} sum_{i,j} M_oo^{(s)T} J^+ M_oo^{(s)}.
 */
struct DfHfForceSpinChannel {
  const double* c_mo{nullptr};        // [nbf, n_mo], row-major
  const double* eps{nullptr};         // [n_mo]
  std::size_t n_occ{0};               // number of occupied orbitals in this channel
  double spin_weight{1.0};            // 2.0 for closed-shell RHF; 1.0 per spin channel for UHF
  const double* density_ao{nullptr};  // optional precomputed C_o C_o^T [nbf, nbf]; built if null
};

/**
 * Compute exact analytic Cartesian nuclear forces (-dE_HF/dR) for closed-shell DF-RHF or
 * unrestricted DF-UHF, including exact Daleckii-Krein pullback when the DF Coulomb metric is
 * spectrally truncated.
 */
inline std::vector<double> compute_df_hf_forces(const DfHfIntegralContext& ctx,
                                                std::span<const DfHfForceSpinChannel> channels,
                                                const tensor::CpuLinalgPlan& plan) {
  if (ctx.one_e == nullptr || ctx.df == nullptr || ctx.j_inv == nullptr || ctx.j_eig == nullptr) {
    throw std::invalid_argument("compute_df_hf_forces requires non-null DF-HF integral context");
  }
  const std::size_t nbf = ctx.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ctx.n_mo;
  const std::size_t naux = ctx.naux;
  const std::size_t ncoord = ctx.one_e->nuclear_repulsion_derivative.size();

  std::vector<double> p_tot(nbf_sq, 0.0);
  std::vector<double> w_tot(nbf_sq, 0.0);
  for (const auto& ch : channels) {
    if (ch.density_ao != nullptr) {
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        p_tot[k] += ch.spin_weight * ch.density_ao[k];
      }
    }
    if (ch.n_occ == 0) {
      continue;
    }
    std::vector<double> co(nbf * ch.n_occ, 0.0);
    std::vector<double> coe(nbf * ch.n_occ, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < ch.n_occ; ++i) {
        const double v = ch.c_mo[mu * n_mo + i];
        co[mu * ch.n_occ + i] = v;
        coe[mu * ch.n_occ + i] = v * ch.eps[i];
      }
    }
    if (ch.density_ao == nullptr) {
      tensor::cpu_gemm('N', 'T', nbf, nbf, ch.n_occ, co.data(), co.data(), p_tot.data(),
                       ch.spin_weight, 1.0, plan);
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, ch.n_occ, coe.data(), co.data(), w_tot.data(),
                     ch.spin_weight, 1.0, plan);
  }

  // Coulomb 2-index and 3-index DF gradient weights:
  //   E_J = 0.5 * v_aux^T J^+ v_aux, where v_aux[Q] = (P_tot | Q) and t_aux = J^+ v_aux.
  std::vector<double> v_aux(naux, 0.0);
  std::vector<double> t_aux(naux, 0.0);
  if (naux > 0 && nbf_sq > 0) {
    tensor::cpu_gemv('T', nbf_sq, naux, ctx.df->three_center.data(), p_tot.data(), v_aux.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemv('N', naux, naux, ctx.j_inv->data(), v_aux.data(), t_aux.data(), 1.0, 0.0,
                     plan);
  }

  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  std::vector<double> w_2c(naux * naux, 0.0);
  std::vector<double> bar_j_inv(ctx.j_truncated ? (naux * naux) : 0, 0.0);
  for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
    for (std::size_t q = 0; q < naux; ++q) {
      w_3c[mn * naux + q] = p_tot[mn] * t_aux[q];
    }
  }
  if (ctx.j_truncated) {
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        bar_j_inv[p * naux + q] = 0.5 * v_aux[p] * v_aux[q];
      }
    }
  } else {
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        w_2c[p * naux + q] = -0.5 * t_aux[p] * t_aux[q];
      }
    }
  }

  // Exchange 2-index and 3-index DF gradient weights per spin channel:
  //   E_K = -sum_s (spin_weight_s / 2) * sum_{i,j} M_oo^{(s)}[.,i,j]^T J^+ M_oo^{(s)}[.,i,j].
  std::vector<double> ao_slice(nbf_sq, 0.0);
  std::vector<double> y_ao(nbf_sq, 0.0);
  for (const auto& ch : channels) {
    if (ch.n_occ == 0 || naux == 0) {
      continue;
    }
    const std::size_t n_o = ch.n_occ;
    const std::size_t oo = n_o * n_o;
    std::vector<double> co(nbf * n_o, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_o; ++i) {
        co[mu * n_o + i] = ch.c_mo[mu * n_mo + i];
      }
    }
    std::vector<double> m_oo(naux * oo, 0.0);
    std::vector<double> tmp(nbf * n_o, 0.0);
    for (std::size_t q = 0; q < naux; ++q) {
      for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
        ao_slice[mn] = ctx.df->three_center[mn * naux + q];
      }
      tensor::cpu_gemm('N', 'N', nbf, n_o, nbf, ao_slice.data(), co.data(), tmp.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', n_o, n_o, nbf, co.data(), tmp.data(), m_oo.data() + q * oo, 1.0,
                       0.0, plan);
    }
    std::vector<double> y_oo(naux * oo, 0.0);
    tensor::cpu_gemm('N', 'N', naux, oo, naux, ctx.j_inv->data(), m_oo.data(), y_oo.data(), 1.0,
                     0.0, plan);
    if (ctx.j_truncated) {
      tensor::cpu_gemm('N', 'T', naux, naux, oo, m_oo.data(), m_oo.data(), bar_j_inv.data(),
                       -0.5 * ch.spin_weight, 1.0, plan);
    } else {
      tensor::cpu_gemm('N', 'T', naux, naux, oo, y_oo.data(), y_oo.data(), w_2c.data(),
                       0.5 * ch.spin_weight, 1.0, plan);
    }
    for (std::size_t q = 0; q < naux; ++q) {
      tensor::cpu_gemm('N', 'N', nbf, n_o, n_o, co.data(), y_oo.data() + q * oo, tmp.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_o, tmp.data(), co.data(), y_ao.data(), 1.0, 0.0, plan);
      for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
        w_3c[mn * naux + q] -= ch.spin_weight * y_ao[mn];
      }
    }
  }
  if (ctx.j_truncated) {
    w_2c = pullback_truncated_metric_inverse(naux, *ctx.j_eig, ctx.j_is_kept, bar_j_inv, plan);
  }

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = ctx.one_e->nuclear_repulsion_derivative[coord];
    const double* dh = ctx.one_e->hcore_derivative.data() + coord * nbf_sq;
    const double* ds = ctx.one_e->overlap_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += p_tot[mn] * dh[mn] - w_tot[mn] * ds[mn];
    }
    const double* d3c = ctx.df->three_center_derivative.data() + coord * nbf_sq * naux;
    for (std::size_t k = 0; k < nbf_sq * naux; ++k) {
      g += w_3c[k] * d3c[k];
    }
    const double* d2c = ctx.df->metric_derivative.data() + coord * naux * naux;
    for (std::size_t k = 0; k < naux * naux; ++k) {
      g += w_2c[k] * d2c[k];
    }
    forces[coord] = -g;
  }
  return forces;
}

/**
 * Single spin-channel descriptor for skeleton DF-HF Fock derivative accumulation.
 *
 * Spin-channel weighting convention:
 *   - Closed-shell RHF passes 1 channel with `response_ao = P_ao` (total closed-shell response
 *     density `P_a + P_b` with `P_a = P_b = 0.5 * P_ao`) and `density_weight = 2.0`:
 *       Tr(P_ao * dF_RHF(D)) = Tr(P_ao * dh) + Tr(P_ao * dJ(2 D)) - Tr(P_ao * dK(D)).
 *   - Unrestricted UHF passes 2 channels (alpha, beta), each with `density_weight = 1.0`:
 *       Tr(P_a * dF_a + P_b * dF_b) = Tr((P_a + P_b) * dh)
 *                                   + Tr((P_a + P_b) * dJ(D_a + D_b))
 *                                   - Tr(P_a * dK(D_a)) - Tr(P_b * dK(D_b)).
 */
struct DfHfSkeletonFockSpinChannel {
  const double* c_mo{nullptr};         // [nbf, n_mo], row-major
  std::size_t n_occ{0};                // number of occupied orbitals in this channel
  const double* response_ao{nullptr};  // symmetric AO response density P_s [nbf, nbf]
  double density_weight{1.0};          // 2.0 for closed-shell RHF (D_tot = 2 D_0); 1.0 for UHF
  const double* density_ao{nullptr};   // optional precomputed C_o C_o^T [nbf, nbf]; built if null
};

/**
 * Accumulate the skeleton DF-HF Fock derivative `sum_s Tr(P_s * dF_s^{(1)} / dR)` into `grad`,
 * using occupied-orbital half-transformed exchange blocks and exact Daleckii-Krein metric inverse
 * pullback when the DF Coulomb metric is spectrally truncated.
 */
inline void accumulate_df_hf_skeleton_fock_gradient(
    const DfHfIntegralContext& ctx, std::span<const DfHfSkeletonFockSpinChannel> channels,
    const tensor::CpuLinalgPlan& plan, std::vector<double>& grad) {
  if (ctx.one_e == nullptr || ctx.df == nullptr || ctx.j_inv == nullptr || ctx.j_eig == nullptr) {
    throw std::invalid_argument(
        "accumulate_df_hf_skeleton_fock_gradient requires non-null DF-HF integral context");
  }
  const std::size_t nbf = ctx.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ctx.n_mo;
  const std::size_t naux = ctx.naux;
  const std::size_t ncoord = grad.size();

  std::vector<double> p_tot(nbf_sq, 0.0);
  std::vector<double> d_tot(nbf_sq, 0.0);
  for (const auto& ch : channels) {
    if (ch.response_ao != nullptr) {
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        p_tot[k] += ch.response_ao[k];
      }
    }
    if (ch.density_ao != nullptr) {
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        d_tot[k] += ch.density_weight * ch.density_ao[k];
      }
    } else if (ch.n_occ > 0) {
      std::vector<double> co(nbf * ch.n_occ, 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < ch.n_occ; ++i) {
          co[mu * ch.n_occ + i] = ch.c_mo[mu * n_mo + i];
        }
      }
      tensor::cpu_gemm('N', 'T', nbf, nbf, ch.n_occ, co.data(), co.data(), d_tot.data(),
                       ch.density_weight, 1.0, plan);
    }
  }

  // Coulomb: Tr(P_tot * dJ(D_tot)) = sum_Q (P_tot|Q)' td_Q + (D_tot|Q)' tp_Q + vp^T d(J^+) vd.
  std::vector<double> vp(naux, 0.0);
  std::vector<double> vd(naux, 0.0);
  std::vector<double> tp(naux, 0.0);
  std::vector<double> td(naux, 0.0);
  if (naux > 0 && nbf_sq > 0) {
    tensor::cpu_gemv('T', nbf_sq, naux, ctx.df->three_center.data(), p_tot.data(), vp.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemv('T', nbf_sq, naux, ctx.df->three_center.data(), d_tot.data(), vd.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemv('N', naux, naux, ctx.j_inv->data(), vp.data(), tp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemv('N', naux, naux, ctx.j_inv->data(), vd.data(), td.data(), 1.0, 0.0, plan);
  }

  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  std::vector<double> w_2c(naux * naux, 0.0);
  std::vector<double> bar_j_inv(ctx.j_truncated ? (naux * naux) : 0, 0.0);
  for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
    for (std::size_t q = 0; q < naux; ++q) {
      w_3c[mn * naux + q] = p_tot[mn] * td[q] + d_tot[mn] * tp[q];
    }
  }
  if (ctx.j_truncated) {
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        bar_j_inv[p * naux + q] = vp[p] * vd[q];
      }
    }
  } else {
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        w_2c[p * naux + q] = -tp[p] * td[q];
      }
    }
  }

  // Exchange: -sum_s Tr(P_s * dK(D_s)) using occupied-orbital half-transformed 3-center blocks
  // T_occ[a, mu, i] = sum_nu (mu nu|a) C_{nu,i} and F_occ = J^+ T_occ.
  std::vector<double> ao_slice(nbf_sq, 0.0);
  std::vector<double> k_slice(nbf_sq, 0.0);
  for (const auto& ch : channels) {
    if (ch.n_occ == 0 || ch.response_ao == nullptr || naux == 0) {
      continue;
    }
    const std::size_t n_o = ch.n_occ;
    std::vector<double> co(nbf * n_o, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_o; ++i) {
        co[mu * n_o + i] = ch.c_mo[mu * n_mo + i];
      }
    }
    std::vector<double> t_occ(naux * nbf * n_o, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = ctx.df->three_center[(mu * nbf + nu) * naux + a];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_o, nbf, ao_slice.data(), co.data(),
                       t_occ.data() + a * nbf * n_o, 1.0, 0.0, plan);
    }
    std::vector<double> f_occ(naux * nbf * n_o, 0.0);
    std::vector<double> pf_occ(naux * nbf * n_o, 0.0);
    tensor::cpu_gemm('N', 'N', naux, nbf * n_o, naux, ctx.j_inv->data(), t_occ.data(), f_occ.data(),
                     1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'N', nbf, n_o, nbf, ch.response_ao, f_occ.data() + a * nbf * n_o,
                       pf_occ.data() + a * nbf * n_o, 1.0, 0.0, plan);
    }
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_o, pf_occ.data() + a * nbf * n_o, co.data(),
                       k_slice.data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const double k_sym = 0.5 * (k_slice[mu * nbf + nu] + k_slice[nu * nbf + mu]);
          w_3c[(mu * nbf + nu) * naux + a] -= 2.0 * k_sym;
        }
      }
    }
    if (ctx.j_truncated) {
      std::vector<double> pt_occ(naux * nbf * n_o, 0.0);
      for (std::size_t a = 0; a < naux; ++a) {
        tensor::cpu_gemm('N', 'N', nbf, n_o, nbf, ch.response_ao, t_occ.data() + a * nbf * n_o,
                         pt_occ.data() + a * nbf * n_o, 1.0, 0.0, plan);
      }
      tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_o, pt_occ.data(), t_occ.data(),
                       bar_j_inv.data(), -1.0, 1.0, plan);
    } else {
      tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_o, pf_occ.data(), f_occ.data(), w_2c.data(),
                       1.0, 1.0, plan);
    }
  }
  if (ctx.j_truncated) {
    w_2c = pullback_truncated_metric_inverse(naux, *ctx.j_eig, ctx.j_is_kept, bar_j_inv, plan);
  }

  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = 0.0;
    const double* dh = ctx.one_e->hcore_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += p_tot[mn] * dh[mn];
    }
    const double* d3c = ctx.df->three_center_derivative.data() + coord * nbf_sq * naux;
    for (std::size_t k = 0; k < nbf_sq * naux; ++k) {
      g += w_3c[k] * d3c[k];
    }
    const double* d2c = ctx.df->metric_derivative.data() + coord * naux * naux;
    for (std::size_t k = 0; k < naux * naux; ++k) {
      g += w_2c[k] * d2c[k];
    }
    grad[coord] += g;
  }
}

}  // namespace generativeqc::posthf::detail

#endif  // GENERATIVEQC_POSTHF_DF_HF_GRADIENT_HELPERS_HPP
