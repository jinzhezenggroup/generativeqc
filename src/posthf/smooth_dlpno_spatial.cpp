#include "posthf/smooth_dlpno_spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_smooth_pno_cpu.hpp"
#include "f12/generated_smooth_spatial_cpu.hpp"
#include "posthf/smooth_dlpno_internal.hpp"

namespace generativeqc::local_cc {
namespace {

using namespace detail;

std::size_t shell_ao_count_local(int l, core::BasisRepresentation rep) {
  return rep == core::kSphericalBasis ? static_cast<std::size_t>(2 * l + 1)
                                      : static_cast<std::size_t>((l + 1) * (l + 2) / 2);
}

std::vector<int> build_basis_atom_map(const core::System& sys) {
  std::vector<int> atoms;
  for (const auto& shell : sys.shells) {
    const std::size_t cnt = shell_ao_count_local(shell.angular_momentum, sys.basis_representation);
    for (std::size_t k = 0; k < cnt; ++k) {
      atoms.push_back(static_cast<int>(shell.atom_index));
    }
  }
  return atoms;
}

// Local regularized fitting metric cache for one occupied pair (i, j):
//   M = W J W + gamma (I - W^2),  K_fit = W M^{-1} W.
// When drop_zero_weight_sparse == true, auxiliary functions with w_P == 0 are dropped to a
// compact active submatrix of dimension m <= naux (preserving value, 1st & 2nd derivatives).
struct LocalFitMetricCache {
  std::vector<std::size_t> active_indices;  // [m]
  std::vector<double> w_act;                // [m]
  std::vector<double> j_act;                // [m, m]
  std::vector<double> z_act;                // M_act^{-1} W_act [m, m]
  std::vector<double> k_fit_act;            // W_act M_act^{-1} W_act [m, m]
  std::size_t metric_rank{0};
  double min_pivot_sq{0.0};
  std::string metric_path{"empty"};
};

LocalFitMetricCache build_local_fit_metric(const std::vector<double>& j_ao, std::size_t naux,
                                           const std::vector<double>& w_fit, double gamma,
                                           bool drop_zero_weight_sparse,
                                           const tensor::CpuLinalgPlan& plan) {
  LocalFitMetricCache out;
  for (std::size_t p = 0; p < naux; ++p) {
    if (!drop_zero_weight_sparse || w_fit[p] > 0.0) {
      out.active_indices.push_back(p);
    }
  }
  const std::size_t m = out.active_indices.size();
  if (m == 0) {
    return out;
  }
  out.w_act.assign(m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    out.w_act[a] = w_fit[out.active_indices[a]];
  }
  out.j_act.assign(m * m, 0.0);
  std::vector<double> m_mat(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = out.active_indices[a];
    for (std::size_t b = 0; b < m; ++b) {
      const std::size_t pb = out.active_indices[b];
      const double jab = 0.5 * (j_ao[pa * naux + pb] + j_ao[pb * naux + pa]);
      out.j_act[a * m + b] = jab;
      m_mat[a * m + b] = out.w_act[a] * jab * out.w_act[b];
    }
    m_mat[a * m + a] += gamma * (1.0 - out.w_act[a] * out.w_act[a]);
  }

  // Exact symmetric SPD solve M_act Z = W_act via lower Cholesky (L L^T = M_act).
  // Cholesky preserves full machine precision on regularized local metrics
  // M = W J W + gamma(I - W^2) under both OpenBLAS and scalar fallback, avoiding
  // Jacobi relative off-diagonal floor corruption of O(gamma) eigenvalues.
  // Fall back to spectral pseudoinverse only if M_act is not numerically SPD.
  std::vector<double> chol = m_mat;
  if (tensor::cpu_cholesky_lower(chol.data(), m, plan) == 0) {
    out.metric_rank = m;
    out.metric_path = "local_cholesky";
    out.min_pivot_sq = chol[0] * chol[0];
    for (std::size_t a = 1; a < m; ++a) {
      const double diag_sq = chol[a * m + a] * chol[a * m + a];
      if (diag_sq < out.min_pivot_sq) out.min_pivot_sq = diag_sq;
    }
    out.z_act.assign(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      out.z_act[a * m + a] = out.w_act[a];
    }
    tensor::cpu_trsm('L', 'L', 'N', 'N', m, m, chol.data(), out.z_act.data(), 1.0, plan);
    tensor::cpu_trsm('L', 'L', 'T', 'N', m, m, chol.data(), out.z_act.data(), 1.0, plan);
    out.k_fit_act.assign(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) {
        out.k_fit_act[a * m + b] = out.w_act[a] * out.z_act[a * m + b];
      }
    }
    return out;
  }

  // Fallback symmetric spectral inversion restricted to nonzero-weight auxiliaries so
  // dense (drop_zero_weight_sparse=false) and sparse paths share the exact same spectrum
  // and eigenvalue cutoff without zero-weight gamma modes distorting max_eval.
  std::vector<std::size_t> nz_pos;
  nz_pos.reserve(m);
  for (std::size_t a = 0; a < m; ++a) {
    if (out.w_act[a] > 0.0) {
      nz_pos.push_back(a);
    }
  }
  out.z_act.assign(m * m, 0.0);
  out.k_fit_act.assign(m * m, 0.0);
  const std::size_t mnz = nz_pos.size();
  if (mnz == 0) {
    return out;
  }
  std::vector<double> m_sub(mnz * mnz, 0.0);
  for (std::size_t a = 0; a < mnz; ++a) {
    for (std::size_t b = 0; b < mnz; ++b) {
      m_sub[a * mnz + b] = m_mat[nz_pos[a] * m + nz_pos[b]];
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(std::move(m_sub), mnz, plan);
  std::vector<double> m_inv_sub(mnz * mnz, 0.0);
  std::vector<double> v_scaled(mnz * mnz, 0.0);
  const double max_eval = eig.values.empty() ? 0.0 : eig.values.back();
  const double cut = std::max(1.0e-14, 1.0e-12 * max_eval);
  out.metric_rank = 0;
  out.min_pivot_sq = 0.0;
  out.metric_path = "local_spectral_nonzero";
  for (std::size_t k = 0; k < mnz; ++k) {
    if (eig.values[k] > cut) {
      if (out.metric_rank == 0 || eig.values[k] < out.min_pivot_sq) {
        out.min_pivot_sq = eig.values[k];
      }
      ++out.metric_rank;
    }
  }
  for (std::size_t r = 0; r < mnz; ++r) {
    for (std::size_t k = 0; k < mnz; ++k) {
      const double inv_l = (eig.values[k] > cut) ? (1.0 / eig.values[k]) : 0.0;
      v_scaled[r * mnz + k] = eig.vectors[r * mnz + k] * inv_l;
    }
  }
  tensor::cpu_gemm('N', 'T', mnz, mnz, mnz, v_scaled.data(), eig.vectors.data(), m_inv_sub.data(),
                   1.0, 0.0, plan);

  for (std::size_t a = 0; a < mnz; ++a) {
    const std::size_t ra = nz_pos[a];
    for (std::size_t b = 0; b < mnz; ++b) {
      const std::size_t rb = nz_pos[b];
      out.z_act[ra * m + rb] = m_inv_sub[a * mnz + b] * out.w_act[rb];
      out.k_fit_act[ra * m + rb] = out.w_act[ra] * out.z_act[ra * m + rb];
    }
  }
  return out;
}

}  // namespace

std::pair<double, double> resolve_smooth_mp2_window(SmoothMp2Preset preset, double custom_n_lo,
                                                    double custom_n_hi) {
  switch (preset) {
    case SmoothMp2Preset::SmoothNormal:
      return {5.0e-9, 1.0e-8};
    case SmoothMp2Preset::SmoothTight:
      return {5.0e-10, 1.0e-9};
    case SmoothMp2Preset::Custom:
      return {custom_n_lo, custom_n_hi};
  }
  throw std::invalid_argument("unknown SmoothMp2Preset");
}

SmoothSpatialDlpnoResult compute_smooth_spatial_dlpno_cpu(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothSpatialDlpnoOptions& options) {
  return detail::compute_smooth_spatial_dlpno_with_triples_hook(obs_system, df_aux_system, options,
                                                                nullptr, nullptr, nullptr);
}

namespace detail {

SmoothSpatialDlpnoResult compute_smooth_spatial_dlpno_with_triples_hook(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothSpatialDlpnoOptions& options, const SmoothTriplesHookFn* triples_hook,
    SmoothTriplesHookOutput* triples_summary_out, std::vector<double>* triples_forces_out,
    const SmoothFocalTPlusHookFn* tplus_hook) {
  if (options.enable_pao_domain &&
      (!std::isfinite(options.pao_lo) || !std::isfinite(options.pao_hi) ||
       options.pao_hi <= options.pao_lo)) {
    throw std::invalid_argument("SmoothSpatialDlpno requires finite pao_lo < pao_hi");
  }
  if (options.enable_pao_domain && options.use_pao_spectral_quintic &&
      (!std::isfinite(options.pao_spec_lo) || !std::isfinite(options.pao_spec_hi) ||
       options.pao_spec_hi <= options.pao_spec_lo)) {
    throw std::invalid_argument("SmoothSpatialDlpno requires finite pao_spec_lo < pao_spec_hi");
  }
  if (options.enable_local_fitting &&
      (!std::isfinite(options.fit_lo) || !std::isfinite(options.fit_hi) ||
       options.fit_hi <= options.fit_lo || !std::isfinite(options.fit_gamma) ||
       options.fit_gamma <= 0.0)) {
    throw std::invalid_argument(
        "SmoothSpatialDlpno requires finite fit_lo < fit_hi and fit_gamma > 0");
  }
  if (options.enable_pair_screening &&
      (!std::isfinite(options.pair_lo) || !std::isfinite(options.pair_hi) ||
       options.pair_hi <= options.pair_lo)) {
    throw std::invalid_argument("SmoothSpatialDlpno requires finite pair_lo < pair_hi");
  }
  const auto [mp2_n_lo, mp2_n_hi] =
      resolve_smooth_mp2_window(options.mp2_preset, options.mp2_n_lo, options.mp2_n_hi);
  if (options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno &&
      (!std::isfinite(mp2_n_lo) || !std::isfinite(mp2_n_hi) || mp2_n_hi <= mp2_n_lo)) {
    throw std::invalid_argument("SmoothMp2Pno requires finite mp2_n_lo < mp2_n_hi");
  }
  if (options.ccsd_options.compute_forces && options.hard_spatial_domain) {
    throw std::invalid_argument("analytic forces are not supported with hard_spatial_domain");
  }
  if (options.ccsd_options.compute_forces && options.mp2_mode == SmoothMp2Mode::HardMp2Pno) {
    throw std::invalid_argument("analytic forces are not supported with HardMp2Pno");
  }
  const auto [cc_n_lo, cc_n_hi] = resolve_smooth_pno_window(
      options.ccsd_options.preset, options.ccsd_options.n_lo, options.ccsd_options.n_hi);
  if (options.include_ccsd) {
    if (!std::isfinite(options.ccsd_options.kappa) || options.ccsd_options.kappa <= 0.0) {
      throw std::invalid_argument("SmoothSpatialDlpno requires finite kappa > 0 when include_ccsd");
    }
    if (options.ccsd_options.mode == SmoothPnoMode::SmoothQuintic &&
        (!std::isfinite(cc_n_lo) || !std::isfinite(cc_n_hi) || cc_n_hi <= cc_n_lo)) {
      throw std::invalid_argument(
          "SmoothSpatialDlpno SmoothQuintic requires finite ccsd_options n_lo < n_hi");
    }
    if (options.ccsd_options.compute_forces &&
        (options.ccsd_options.mode == SmoothPnoMode::HardPnoMp2Recovery ||
         options.ccsd_options.mode == SmoothPnoMode::StepWeight)) {
      throw std::invalid_argument(
          "analytic forces require SmoothQuintic or FullCanonical when include_ccsd=true");
    }
  }

  const auto& ccopts = options.ccsd_options;
  const auto& plan = ccopts.linalg_plan;
  ScopedSmoothPlan scoped_plan(plan);
  std::size_t total_work = 0;

  // 1. Converge closed-shell DF-RHF reference (caching S and J eigendecompositions).
  const auto ref = run_df_rhf_ref(obs_system, df_aux_system, ccopts.compute_forces, ccopts);
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo_full = ref.n_mo;
  const std::size_t n_occ_tot = ref.n_occ;
  const std::size_t n_vir = ref.n_vir;
  const std::size_t naux = ref.naux;
  const std::size_t n_atoms = obs_system.atoms.size();
  const std::size_t n_frz = ccopts.n_frozen_core;
  if (n_frz >= n_occ_tot) {
    throw std::invalid_argument(
        "SmoothSpatialDlpno n_frozen_core must be strictly less than occupied orbital count");
  }
  const std::size_t n_occ = n_occ_tot - n_frz;  // active occupied orbitals
  const std::size_t n_mo = n_occ + n_vir;       // active MO space
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;
  auto full_mo_idx = [n_frz, n_occ, n_occ_tot](std::size_t r) noexcept {
    return (r < n_occ) ? (n_frz + r) : (n_occ_tot + (r - n_occ));
  };

  const auto ao_atoms = build_basis_atom_map(obs_system);
  const auto aux_atoms = build_basis_atom_map(df_aux_system);
  if (ao_atoms.size() != nbf || aux_atoms.size() != naux) {
    throw std::runtime_error("basis atom map size mismatch in SmoothSpatialDlpno");
  }

  // Extract canonical active C_occ [nbf, n_occ], C_vir [nbf, n_vir], and total AO density.
  std::vector<double> c_occ_all(nbf * n_occ_tot, 0.0);
  std::vector<double> c_occ_can(nbf * n_occ, 0.0);
  std::vector<double> c_vir(nbf * n_vir, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ_tot; ++i) {
      c_occ_all[mu * n_occ_tot + i] = ref.c_mo[mu * n_mo_full + i];
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ_can[mu * n_occ + i] = ref.c_mo[mu * n_mo_full + (n_frz + i)];
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      c_vir[mu * n_vir + a] = ref.c_mo[mu * n_mo_full + (n_occ_tot + a)];
    }
  }
  std::vector<double> scf_density(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_tot, c_occ_all.data(), c_occ_all.data(),
                   scf_density.data(), 1.0, 0.0, plan);

  // 2. Pipek-Mezey (Mulliken) localization on the active occupied space [n_frz, n_occ_tot).
  PipekMezeyResult pm{};
  std::vector<double> u_loc(oo, 0.0);
  std::vector<double> l_occ(nbf * n_occ, 0.0);
  const bool do_localize = ccopts.localize_occupied && (n_occ > 1);
  if (do_localize) {
    pm = localize_pipek_mezey_mulliken(
        obs_system, c_occ_can, ref.one_e.overlap, n_occ, ccopts.localization_tolerance,
        ccopts.localization_max_sweeps, ccopts.initial_localization_rotation, plan);
    u_loc = pm.rotation;
    l_occ = pm.localized_occ;
  } else {
    for (std::size_t i = 0; i < n_occ; ++i) {
      u_loc[i * n_occ + i] = 1.0;
    }
    l_occ = c_occ_can;
  }

  // 3. SO(3)-invariant atom-summed spatial proximity descriptors from SL = S * L:
  //    d_atom[i, A] = sum_{mu in A} (S L)_{mu, i}^2 >= 0.
  //    All PAO, local-fitting, and pair-screening weights depend only on d_atom so every AO
  //    on atom A shares the same scalar weight and rigid 3D rotations preserve energy & forces.
  std::vector<double> sl(nbf * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ref.one_e.overlap.data(), l_occ.data(), sl.data(),
                   1.0, 0.0, plan);
  std::vector<double> d_atom(n_occ * n_atoms, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const std::size_t atom = static_cast<std::size_t>(ao_atoms[mu]);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double v = sl[mu * n_occ + i] * sl[mu * n_occ + i];
      d_atom[i * n_atoms + atom] += v;
    }
  }

  // Per-orbital & per-pair spatial weights (C2 quintic or hard step control when
  // hard_spatial_domain == true, all SO(3)-invariant atom-summed):
  std::vector<double> w_pao_atom(n_occ * n_atoms, 1.0);
  std::vector<double> w_pao_i(n_occ * nbf, 1.0);
  if (options.enable_pao_domain) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_atoms; ++a) {
        const double d_ia = d_atom[i * n_atoms + a];
        w_pao_atom[i * n_atoms + a] =
            options.hard_spatial_domain ? (d_ia >= options.pao_hi ? 1.0 : 0.0)
                                        : quintic_smoothstep(d_ia, options.pao_lo, options.pao_hi);
      }
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const std::size_t atom = static_cast<std::size_t>(ao_atoms[mu]);
        w_pao_i[i * nbf + mu] = w_pao_atom[i * n_atoms + atom];
      }
    }
  }
  std::vector<double> w_fit_i(n_occ * n_atoms, 1.0);
  if (options.enable_local_fitting) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_atoms; ++a) {
        const double d_ia = d_atom[i * n_atoms + a];
        w_fit_i[i * n_atoms + a] = options.hard_spatial_domain
                                       ? (d_ia >= options.fit_hi ? 1.0 : 0.0)
                                       : quintic_smoothstep(d_ia, options.fit_lo, options.fit_hi);
      }
    }
  }
  std::vector<double> s_pair(oo, 0.0);
  std::vector<double> w_pair(oo, 1.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      double acc = 0.0;
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        acc += d_atom[i * n_atoms + atom] * d_atom[j * n_atoms + atom];
      }
      s_pair[i * n_occ + j] = acc;
      if (options.enable_pair_screening) {
        w_pair[i * n_occ + j] = options.hard_spatial_domain
                                    ? (acc >= options.pair_hi ? 1.0 : 0.0)
                                    : quintic_smoothstep(acc, options.pair_lo, options.pair_hi);
      }
    }
  }

  // 4. Smooth PAO virtual filter F_sp[ij] from U_v = S^{1/2} C_vir and A_ij = U_v^T diag(w_pao[ij])
  // U_v.
  //    Build symmetric S^{1/2} from cached ref.s_eig.
  std::vector<double> s_half(nbf_sq, 0.0);
  {
    std::vector<double> vs(nbf_sq, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t k = 0; k < nbf; ++k) {
        const double sk = ref.s_eig.values[k] > 1.0e-14 ? std::sqrt(ref.s_eig.values[k]) : 0.0;
        vs[mu * nbf + k] = ref.s_eig.vectors[mu * nbf + k] * sk;
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, vs.data(), ref.s_eig.vectors.data(), s_half.data(),
                     1.0, 0.0, plan);
  }
  std::vector<double> u_v(nbf * n_vir, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, s_half.data(), c_vir.data(), u_v.data(), 1.0, 0.0,
                   plan);

  namespace sp_aot = generativeqc::cc::smooth_spatial_aot;
  namespace pno_aot = generativeqc::cc::smooth_pno_aot;
  const std::size_t sp_arena_sz = std::max({
      sp_aot::smooth_spatial_pao_gram_arena_elements(nbf, n_vir),
      sp_aot::smooth_spatial_pao_gram_vjp_arena_elements(nbf, n_vir),
      sp_aot::smooth_spatial_combine_filter_arena_elements(nbf, n_vir),
      sp_aot::smooth_spatial_combine_filter_vjp_arena_elements(nbf, n_vir),
  });
  std::vector<double> sp_arena(sp_arena_sz, 0.0);
  const std::size_t pno_arena_sz = std::max({
      pno_aot::smooth_pno_pair_density_arena_elements(n_vir),
      pno_aot::smooth_pno_pair_density_vjp_arena_elements(n_vir),
      pno_aot::smooth_pno_weighted_residual_arena_elements(n_vir),
      pno_aot::smooth_pno_weighted_residual_vjp_arena_elements(n_vir),
  });
  std::vector<double> pno_arena(pno_arena_sz, 0.0);

  std::vector<std::vector<double>> w_pao_ij(oo, std::vector<double>(nbf, 1.0));
  std::vector<std::vector<std::size_t>> active_pao_idx(oo);
  std::vector<std::vector<double>> a_pao(oo, std::vector<double>(vv, 0.0));
  std::vector<tensor::CpuSymmetricEigenResult> a_pao_eigs(oo);
  std::vector<std::vector<double>> f_sp(oo, std::vector<double>(vv, 0.0));

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      const std::size_t ij = i * n_occ + j;
      if (!options.enable_pao_domain) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          a_pao[ij][a * n_vir + a] = 1.0;
          f_sp[ij][a * n_vir + a] = 1.0;
        }
        continue;
      }
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double wi = w_pao_i[i * nbf + mu];
        const double wj = w_pao_i[j * nbf + mu];
        const double wij = wi + wj - wi * wj;
        w_pao_ij[ij][mu] = wij;
        if (!options.drop_zero_weight_sparse || wij > 0.0) {
          active_pao_idx[ij].push_back(mu);
        }
      }
      const std::size_t m_ao = active_pao_idx[ij].size();
      if (m_ao > 0) {
        std::vector<double> uv_act(m_ao * n_vir, 0.0);
        std::vector<double> w_act(m_ao, 0.0);
        for (std::size_t r = 0; r < m_ao; ++r) {
          const std::size_t mu = active_pao_idx[ij][r];
          w_act[r] = w_pao_ij[ij][mu];
          std::copy_n(u_v.data() + mu * n_vir, n_vir, uv_act.data() + r * n_vir);
        }
        sp_aot::smooth_spatial_pao_gram_Inputs gin{uv_act.data(), w_act.data()};
        const auto gout = sp_aot::run_smooth_spatial_pao_gram_cpu(
            m_ao, n_vir, gin, sp_arena.data(), sp_arena.size(), &dispatch_smooth_gemm);
        total_work += sp_aot::smooth_spatial_pao_gram_contraction_work(m_ao, n_vir);
        std::copy_n(gout.gram, vv, a_pao[ij].data());
      }
      // Symmetrize A_ij cleanly.
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = a + 1; b < n_vir; ++b) {
          const double s = 0.5 * (a_pao[ij][a * n_vir + b] + a_pao[ij][b * n_vir + a]);
          a_pao[ij][a * n_vir + b] = s;
          a_pao[ij][b * n_vir + a] = s;
        }
      }
      if (!options.use_pao_spectral_quintic) {
        f_sp[ij] = a_pao[ij];
      } else {
        a_pao_eigs[ij] = tensor::cpu_symmetric_eigen(a_pao[ij], n_vir, plan);
        std::vector<double> vw(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t p = 0; p < n_vir; ++p) {
            const double ev = a_pao_eigs[ij].values[p];
            const double fp =
                options.hard_spatial_domain
                    ? (ev >= options.pao_spec_hi ? 1.0 : 0.0)
                    : quintic_smoothstep(ev, options.pao_spec_lo, options.pao_spec_hi);
            vw[a * n_vir + p] = a_pao_eigs[ij].vectors[a * n_vir + p] * fp;
          }
        }
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, vw.data(), a_pao_eigs[ij].vectors.data(),
                         f_sp[ij].data(), 1.0, 0.0, plan);
      }
    }
  }

  // 5. Raw localized MO 3-center integrals I_raw[i, P, a] = sum_{mu, nu} L[mu, i] (mu nu|P)
  // C_vir[nu, a]
  //    and smooth local density-fitted pair integrals K_loc[ij, a, b] & PAO-filtered K_sp[ij, a,
  //    b].
  std::vector<double> i_raw(n_occ * naux * n_vir, 0.0);
  {
    std::vector<double> ao_slice(nbf_sq, 0.0);
    std::vector<double> half_v(nbf * n_vir, 0.0);
    std::vector<double> block_ov(ov, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + p];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, ao_slice.data(), c_vir.data(), half_v.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('T', 'N', n_occ, n_vir, nbf, l_occ.data(), half_v.data(), block_ov.data(),
                       1.0, 0.0, plan);
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(block_ov.data() + i * n_vir, n_vir, i_raw.data() + (i * naux + p) * n_vir);
      }
    }
  }

  std::vector<std::vector<double>> w_fit_ij(oo, std::vector<double>(naux, 1.0));
  std::vector<LocalFitMetricCache> fit_caches(ccopts.compute_forces ? oo : 0);
  std::vector<std::size_t> fit_metric_ranks(oo, ref.j_kept.size());
  std::vector<double> fit_metric_min_diags(
      oo, ref.j_kept.empty() ? 0.0 : ref.j_eig.values[ref.j_kept.front()]);
  std::vector<std::string> fit_metric_paths(oo, "global_df");
  std::vector<double> k_loc(oo * vv, 0.0);
  std::vector<double> k_sp(oo * vv, 0.0);

  // When enable_local_fitting == false, all pairs share exact global J^{-1} = ref.j_inv!
  std::vector<double> global_jinv_i_raw;
  if (!options.enable_local_fitting) {
    global_jinv_i_raw.assign(n_occ * naux * n_vir, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      tensor::cpu_gemm('N', 'N', naux, n_vir, naux, ref.j_inv.data(),
                       i_raw.data() + i * naux * n_vir, global_jinv_i_raw.data() + i * naux * n_vir,
                       1.0, 0.0, plan);
    }
  }

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      const std::size_t ij = i * n_occ + j;
      if (!options.enable_local_fitting) {
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, naux, i_raw.data() + i * naux * n_vir,
                         global_jinv_i_raw.data() + j * naux * n_vir, k_loc.data() + ij * vv, 1.0,
                         0.0, plan);
      } else {
        for (std::size_t p = 0; p < naux; ++p) {
          const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
          const double wi = w_fit_i[i * n_atoms + atom];
          const double wj = w_fit_i[j * n_atoms + atom];
          w_fit_ij[ij][p] = wi + wj - wi * wj;
        }
        LocalFitMetricCache fc_tmp =
            build_local_fit_metric(ref.df.metric, naux, w_fit_ij[ij], options.fit_gamma,
                                   options.drop_zero_weight_sparse, plan);
        fit_metric_ranks[ij] = fc_tmp.metric_rank;
        fit_metric_min_diags[ij] = fc_tmp.min_pivot_sq;
        fit_metric_paths[ij] = fc_tmp.metric_path;
        const LocalFitMetricCache& fc =
            ccopts.compute_forces ? (fit_caches[ij] = std::move(fc_tmp)) : fc_tmp;
        const std::size_t m = fc.active_indices.size();
        if (m > 0) {
          std::vector<double> ia_act(m * n_vir, 0.0), jb_act(m * n_vir, 0.0), kjb(m * n_vir, 0.0);
          for (std::size_t r = 0; r < m; ++r) {
            const std::size_t p = fc.active_indices[r];
            std::copy_n(i_raw.data() + (i * naux + p) * n_vir, n_vir, ia_act.data() + r * n_vir);
            std::copy_n(i_raw.data() + (j * naux + p) * n_vir, n_vir, jb_act.data() + r * n_vir);
          }
          tensor::cpu_gemm('N', 'N', m, n_vir, m, fc.k_fit_act.data(), jb_act.data(), kjb.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, n_vir, m, ia_act.data(), kjb.data(),
                           k_loc.data() + ij * vv, 1.0, 0.0, plan);
        }
      }

      // Apply PAO virtual filter: K_sp[ij] = F_sp[ij] K_loc[ij] F_sp[ij]^T.
      if (!options.enable_pao_domain) {
        std::copy_n(k_loc.data() + ij * vv, vv, k_sp.data() + ij * vv);
      } else {
        std::vector<double> tmp(vv, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, f_sp[ij].data(), k_loc.data() + ij * vv,
                         tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), f_sp[ij].data(),
                         k_sp.data() + ij * vv, 1.0, 0.0, plan);
      }
    }
  }

  // 6. Exact noncanonical local DF-MP2 amplitudes T0 driven by moving K_sp[ij]:
  //    K_can = U K_sp U^T -> T_can = K_can / (eps_k + eps_l - eps_a - eps_b) -> T0 = U^T T_can U.
  std::vector<double> k_half(oo * vv, 0.0), k_can(oo * vv, 0.0);
  tensor::cpu_gemm('N', 'N', n_occ, n_occ * vv, n_occ, u_loc.data(), k_sp.data(), k_half.data(),
                   1.0, 0.0, plan);
  for (std::size_t k = 0; k < n_occ; ++k) {
    tensor::cpu_gemm('N', 'N', n_occ, vv, n_occ, u_loc.data(), k_half.data() + k * n_occ * vv,
                     k_can.data() + k * n_occ * vv, 1.0, 0.0, plan);
  }
  std::vector<double> t_can(oo * vv, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t l = 0; l < n_occ; ++l) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double denom = ref.eps[n_frz + k] + ref.eps[n_frz + l] - ref.eps[n_occ_tot + a] -
                               ref.eps[n_occ_tot + b];
          t_can[(k * n_occ + l) * vv + a * n_vir + b] =
              k_can[(k * n_occ + l) * vv + a * n_vir + b] / denom;
        }
      }
    }
  }
  std::vector<double> t0_half(oo * vv, 0.0), t0(oo * vv, 0.0);
  tensor::cpu_gemm('T', 'N', n_occ, n_occ * vv, n_occ, u_loc.data(), t_can.data(), t0_half.data(),
                   1.0, 0.0, plan);
  for (std::size_t i = 0; i < n_occ; ++i) {
    tensor::cpu_gemm('T', 'N', n_occ, vv, n_occ, u_loc.data(), t0_half.data() + i * n_occ * vv,
                     t0.data() + i * n_occ * vv, 1.0, 0.0, plan);
  }

  // 7. Per-pair PNO density D_ij(T0_ij) via AOT smooth_pno_pair_density, optional MP2-PNO filter
  //    W_mp2[ij], and smooth local DF-MP2 baseline energy E_c^{loc-MP2}.
  std::vector<tensor::CpuSymmetricEigenResult> pair_eigs(oo);
  std::vector<std::vector<double>> pair_densities(oo, std::vector<double>(vv, 0.0));
  std::vector<std::vector<double>> w_mp2(oo, std::vector<double>(vv, 0.0));
  std::vector<double> t_mp2_eff(oo * vv, 0.0);
  double e_loc_mp2 = 0.0;
  std::vector<double> orbital_mp2_energies(n_occ, 0.0);

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      const std::size_t ij = i * n_occ + j;
      const double inv_sym = (i == j) ? 0.5 : 1.0;
      pno_aot::smooth_pno_pair_density_Inputs din{&inv_sym, t0.data() + ij * vv};
      const auto dout = pno_aot::run_smooth_pno_pair_density_cpu(
          n_vir, din, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
      total_work += pno_aot::smooth_pno_pair_density_contraction_work(n_vir);
      std::vector<double> dmat(vv, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          dmat[a * n_vir + b] = 0.5 * (dout.density[a * n_vir + b] + dout.density[b * n_vir + a]);
        }
      }
      pair_densities[ij] = dmat;
      pair_eigs[ij] = tensor::cpu_symmetric_eigen(std::move(dmat), n_vir, plan);

      if (options.mp2_mode == SmoothMp2Mode::FullParent) {
        for (std::size_t a = 0; a < n_vir; ++a) w_mp2[ij][a * n_vir + a] = 1.0;
        std::copy_n(t0.data() + ij * vv, vv, t_mp2_eff.data() + ij * vv);
      } else {
        std::vector<double> vw(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t p = 0; p < n_vir; ++p) {
            const double occ_n = pair_eigs[ij].values[p];
            const double wval = (options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno)
                                    ? quintic_smoothstep(occ_n, mp2_n_lo, mp2_n_hi)
                                    : ((occ_n >= mp2_n_hi) ? 1.0 : 0.0);
            vw[a * n_vir + p] = pair_eigs[ij].vectors[a * n_vir + p] * wval;
          }
        }
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, vw.data(), pair_eigs[ij].vectors.data(),
                         w_mp2[ij].data(), 1.0, 0.0, plan);
        std::vector<double> tmp(vv, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_mp2[ij].data(), t0.data() + ij * vv,
                         tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), w_mp2[ij].data(),
                         t_mp2_eff.data() + ij * vv, 1.0, 0.0, plan);
      }

      const double wp = w_pair[ij];
      double e_pair_mp2 = 0.0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double tab = t_mp2_eff[ij * vv + a * n_vir + b];
          const double tba = t_mp2_eff[ij * vv + b * n_vir + a];
          e_pair_mp2 += wp * (2.0 * tab - tba) * k_sp[ij * vv + a * n_vir + b];
        }
      }
      e_loc_mp2 += e_pair_mp2;
      orbital_mp2_energies[i] += 0.5 * e_pair_mp2;
      orbital_mp2_energies[j] += 0.5 * e_pair_mp2;
    }
  }

  // Build localized active f_loc [n_mo, n_mo] and b_loc [naux, n_mo, n_mo] (active occ + vir).
  std::vector<double> r_mo(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      r_mo[i * n_mo + j] = u_loc[i * n_occ + j];
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    r_mo[(n_occ + a) * n_mo + (n_occ + a)] = 1.0;
  }
  std::vector<double> f_loc(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      double acc = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) {
        acc += u_loc[k * n_occ + i] * ref.eps[n_frz + k] * u_loc[k * n_occ + j];
      }
      f_loc[i * n_mo + j] = acc;
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    f_loc[(n_occ + a) * n_mo + (n_occ + a)] = ref.eps[n_occ_tot + a];
  }

  // 8. Optional coupled moving-domain Smooth PNO DF-CCSD.
  std::vector<double> b_loc;
  std::vector<std::vector<double>> w_pno(oo, std::vector<double>(vv, 0.0));
  std::vector<std::vector<double>> w_eff(oo, std::vector<double>(vv, 0.0));
  std::vector<tensor::CpuSymmetricEigenResult> weff_eigs(oo);
  std::vector<double> t1(ov, 0.0);
  std::vector<double> t2 = t0;
  CcsdResidualCache final_cache;
  std::size_t ccsd_iters = 0;
  std::size_t lambda_iters = 0;
  double e_cc_inc = 0.0;
  const bool use_singles_filter =
      ccopts.filter_singles && (ccopts.mode != SmoothPnoMode::FullCanonical);

  auto eval_local_cc_pair_energy = [&](const std::vector<double>& a1,
                                       const std::vector<double>& a2) {
    double e = 0.0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const std::size_t ij = i * n_occ + j;
        const double wp = w_pair[ij];
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double tau_ab =
                a2[ij * vv + a * n_vir + b] + a1[i * n_vir + a] * a1[j * n_vir + b];
            const double tau_ba =
                a2[ij * vv + b * n_vir + a] + a1[i * n_vir + b] * a1[j * n_vir + a];
            e += wp * (2.0 * tau_ab - tau_ba) * k_sp[ij * vv + a * n_vir + b];
          }
        }
      }
    }
    return e;
  };

  std::vector<double> b_can_act;
  if (options.include_ccsd) {
    b_can_act.assign(naux * n_mo * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bc_full = ref.b_can.data() + p * n_mo_full * n_mo_full;
      double* bc_act = b_can_act.data() + p * n_mo * n_mo;
      for (std::size_t r = 0; r < n_mo; ++r) {
        const std::size_t fr = full_mo_idx(r);
        for (std::size_t s = 0; s < n_mo; ++s) {
          bc_act[r * n_mo + s] = bc_full[fr * n_mo_full + full_mo_idx(s)];
        }
      }
    }
    b_loc.assign(naux * n_mo * n_mo, 0.0);
    {
      std::vector<double> tmp(n_mo * n_mo, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bc = b_can_act.data() + p * n_mo * n_mo;
        tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bc, r_mo.data(), tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, r_mo.data(), tmp.data(),
                         b_loc.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
      }
    }

    for (std::size_t ij = 0; ij < oo; ++ij) {
      std::vector<double> vw(vv, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t p = 0; p < n_vir; ++p) {
          const double occ_n = pair_eigs[ij].values[p];
          double wval = 1.0;
          if (ccopts.mode == SmoothPnoMode::SmoothQuintic) {
            wval = quintic_smoothstep(occ_n, cc_n_lo, cc_n_hi);
          } else if (ccopts.mode == SmoothPnoMode::HardPnoMp2Recovery ||
                     ccopts.mode == SmoothPnoMode::StepWeight) {
            wval = (occ_n >= cc_n_hi) ? 1.0 : 0.0;
          }
          vw[a * n_vir + p] = pair_eigs[ij].vectors[a * n_vir + p] * wval;
        }
      }
      tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, vw.data(), pair_eigs[ij].vectors.data(),
                       w_pno[ij].data(), 1.0, 0.0, plan);

      // Combine smooth spatial + PNO filters via AOT smooth_spatial_combine_filter:
      //   W_eff[ij] = w_pair[ij] * F_sp[ij] W_pno[ij] F_sp[ij]^T.
      sp_aot::smooth_spatial_combine_filter_Inputs cin{f_sp[ij].data(), &w_pair[ij],
                                                       w_pno[ij].data()};
      const auto cout = sp_aot::run_smooth_spatial_combine_filter_cpu(
          nbf, n_vir, cin, sp_arena.data(), sp_arena.size(), &dispatch_smooth_gemm);
      total_work += sp_aot::smooth_spatial_combine_filter_contraction_work(nbf, n_vir);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          w_eff[ij][a * n_vir + b] = 0.5 * (cout.w_eff[a * n_vir + b] + cout.w_eff[b * n_vir + a]);
        }
      }
      weff_eigs[ij] = tensor::cpu_symmetric_eigen(w_eff[ij], n_vir, plan);
    }

    if (ccopts.mode == SmoothPnoMode::HardPnoMp2Recovery) {
      std::vector<double> tmp(vv, 0.0);
      for (std::size_t ij = 0; ij < oo; ++ij) {
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_eff[ij].data(), t2.data() + ij * vv,
                         tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), w_eff[ij].data(),
                         t2.data() + ij * vv, 1.0, 0.0, plan);
      }
    }

    std::vector<std::vector<double>> weff_vir_diag(oo, std::vector<double>(n_vir, 0.0));
    for (std::size_t ij = 0; ij < oo; ++ij) {
      for (std::size_t p = 0; p < n_vir; ++p) {
        double e_p = 0.0;
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double v = weff_eigs[ij].vectors[a * n_vir + p];
          e_p += v * v * ref.eps[n_occ_tot + a];
        }
        weff_vir_diag[ij][p] = e_p;
      }
    }

    auto precondition_step = [&](const std::vector<double>& f1, const std::vector<double>& f2,
                                 std::vector<double>& dt1, std::vector<double>& dt2) {
      dt1.assign(ov, 0.0);
      dt2.assign(oo * vv, 0.0);
      std::vector<double> tmp_v(n_vir, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        const std::size_t ii = i * n_occ + i;
        const double f_ii = f_loc[i * n_mo + i];
        if (!use_singles_filter) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            dt1[i * n_vir + a] = -f1[i * n_vir + a] / (ref.eps[n_occ_tot + a] - f_ii);
          }
        } else {
          tensor::cpu_gemv('T', n_vir, n_vir, weff_eigs[ii].vectors.data(), f1.data() + i * n_vir,
                           tmp_v.data(), 1.0, 0.0, plan);
          for (std::size_t p = 0; p < n_vir; ++p) {
            const double w = std::clamp(weff_eigs[ii].values[p], 0.0, 1.0);
            const double gap = std::max(0.05, weff_vir_diag[ii][p] - f_ii);
            tmp_v[p] = -tmp_v[p] / ((1.0 - w) * ccopts.kappa + w * gap);
          }
          tensor::cpu_gemv('N', n_vir, n_vir, weff_eigs[ii].vectors.data(), tmp_v.data(),
                           dt1.data() + i * n_vir, 1.0, 0.0, plan);
        }
      }
      std::vector<double> tmp(vv, 0.0), rot(vv, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        const double f_ii = f_loc[i * n_mo + i];
        for (std::size_t j = 0; j < n_occ; ++j) {
          const std::size_t ij = i * n_occ + j;
          const double f_jj = f_loc[j * n_mo + j];
          const double* v_mat = weff_eigs[ij].vectors.data();
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, f2.data() + ij * vv, v_mat, tmp.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, v_mat, tmp.data(), rot.data(), 1.0, 0.0,
                           plan);
          for (std::size_t p = 0; p < n_vir; ++p) {
            const double wp = std::clamp(weff_eigs[ij].values[p], 0.0, 1.0);
            for (std::size_t q = 0; q < n_vir; ++q) {
              const double wq = std::clamp(weff_eigs[ij].values[q], 0.0, 1.0);
              const double m = wp * wq;
              const double gap =
                  std::max(0.1, weff_vir_diag[ij][p] + weff_vir_diag[ij][q] - f_ii - f_jj);
              rot[p * n_vir + q] = -rot[p * n_vir + q] / ((1.0 - m) * ccopts.kappa + m * gap);
            }
          }
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, v_mat, rot.data(), tmp.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), v_mat, dt2.data() + ij * vv,
                           1.0, 0.0, plan);
        }
      }
    };

    const std::vector<double> zero_t0(vv, 0.0);
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> diis_vecs, diis_errs;
    double prev_e = std::numeric_limits<double>::quiet_NaN();
    bool converged = false;

    for (std::size_t iter = 1; iter <= ccopts.ccsd_max_iterations; ++iter) {
      final_cache = eval_t1_dressed_ccsd_residual(n_occ, n_vir, naux, ccopts.ladder_aux_tile, t1,
                                                  t2, b_loc, f_loc, plan, total_work);
      std::vector<double> f1 = final_cache.r1;
      if (use_singles_filter) {
        std::vector<double> wt(n_vir, 0.0), wr(n_vir, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t ii = i * n_occ + i;
          tensor::cpu_gemv('N', n_vir, n_vir, w_eff[ii].data(), t1.data() + i * n_vir, wt.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemv('N', n_vir, n_vir, w_eff[ii].data(), final_cache.r1.data() + i * n_vir,
                           wr.data(), 1.0, 0.0, plan);
          for (std::size_t a = 0; a < n_vir; ++a) {
            f1[i * n_vir + a] = ccopts.kappa * (t1[i * n_vir + a] - wt[a]) + wr[a];
          }
        }
      }
      std::vector<double> f2(oo * vv, 0.0);
      for (std::size_t ij = 0; ij < oo; ++ij) {
        pno_aot::smooth_pno_weighted_residual_Inputs win{};
        win.filter = w_eff[ij].data();
        win.kappa = &ccopts.kappa;
        win.r_ccsd = final_cache.r2.data() + ij * vv;
        win.t = t2.data() + ij * vv;
        win.t0 = (ccopts.mode == SmoothPnoMode::HardPnoMp2Recovery) ? zero_t0.data()
                                                                    : (t0.data() + ij * vv);
        const auto wout = pno_aot::run_smooth_pno_weighted_residual_cpu(
            n_vir, win, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
        total_work += pno_aot::smooth_pno_weighted_residual_contraction_work(n_vir);
        std::copy_n(wout.residual, vv, f2.data() + ij * vv);
      }

      double res_sq = 0.0;
      for (double v : f1) res_sq += v * v;
      for (double v : f2) res_sq += v * v;
      const double res_norm = std::sqrt(res_sq / static_cast<double>(ov + oo * vv));
      const double cur_e = eval_local_cc_pair_energy(t1, t2);
      const double delta_e = std::isfinite(prev_e) ? std::abs(cur_e - prev_e) : 1.0;
      prev_e = cur_e;
      ccsd_iters = iter;
      if (res_norm < ccopts.ccsd_amplitude_tolerance && delta_e < ccopts.ccsd_energy_tolerance) {
        converged = true;
        break;
      }

      std::vector<double> dt1, dt2;
      precondition_step(f1, f2, dt1, dt2);
      for (std::size_t k = 0; k < ov; ++k) t1[k] += dt1[k];
      for (std::size_t k = 0; k < oo * vv; ++k) t2[k] += dt2[k];
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = i; j < n_occ; ++j) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
              const std::size_t jiba = (j * n_occ + i) * vv + b * n_vir + a;
              const double sym = 0.5 * (t2[ijab] + t2[jiba]);
              t2[ijab] = sym;
              t2[jiba] = sym;
            }
          }
        }
      }

      std::vector<double> state_v(ov + oo * vv, 0.0), err_v(ov + oo * vv, 0.0);
      std::copy(t1.begin(), t1.end(), state_v.begin());
      std::copy(t2.begin(), t2.end(), state_v.begin() + static_cast<std::ptrdiff_t>(ov));
      std::copy(dt1.begin(), dt1.end(), err_v.begin());
      std::copy(dt2.begin(), dt2.end(), err_v.begin() + static_cast<std::ptrdiff_t>(ov));
      if (diis_vecs.size() == kMaxDiis) {
        diis_vecs.erase(diis_vecs.begin());
        diis_errs.erase(diis_errs.begin());
      }
      diis_vecs.push_back(std::move(state_v));
      diis_errs.push_back(std::move(err_v));
      extrapolate_pulay_diis(diis_vecs, diis_errs, t1, t2, ov, oo * vv);
    }
    if (!converged) {
      throw std::runtime_error("SmoothSpatialDlpno weighted CCSD failed to converge");
    }

    const std::vector<double> zero_t1(ov, 0.0);
    double e_t0_matched = eval_local_cc_pair_energy(zero_t1, t0);
    if (ccopts.mode == SmoothPnoMode::HardPnoMp2Recovery) {
      std::vector<double> t0_proj(oo * vv, 0.0), tmp(vv, 0.0);
      for (std::size_t ij = 0; ij < oo; ++ij) {
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_eff[ij].data(), t0.data() + ij * vv,
                         tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), w_eff[ij].data(),
                         t0_proj.data() + ij * vv, 1.0, 0.0, plan);
      }
      e_t0_matched = eval_local_cc_pair_energy(zero_t1, t0_proj);
    }
    e_cc_inc = eval_local_cc_pair_energy(t1, t2) - e_t0_matched;
  }

  // Populate diagnostics (hard selectors AND smooth weights at the same geometry).
  SmoothSpatialDlpnoResult res;
  res.hf_energy = ref.total_energy;
  res.mp2_corr_energy = e_loc_mp2;
  res.local_cc_increment_energy = e_cc_inc;
  res.corr_energy = e_loc_mp2 + e_cc_inc;
  res.total_energy = res.hf_energy + res.corr_energy;
  res.n_occ = n_occ_tot;
  res.n_frozen_core = n_frz;
  res.n_active_occ = n_occ;
  res.n_vir = n_vir;
  res.n_aux = naux;
  res.scf_iterations = ref.iterations;
  res.localization_sweeps = pm.sweeps;
  res.ccsd_iterations = ccsd_iters;
  res.localization_rotation = u_loc;
  res.orbital_mp2_energies = orbital_mp2_energies;
  res.canonical_mo_coeffs = ref.c_mo;
  res.canonical_mo_energies = ref.eps;
  res.localized_occ_coeffs = l_occ;
  res.global_metric_rank = ref.j_kept.size();
  res.obs_overlap = ref.one_e.overlap;
  res.scf_density = scf_density;

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = i; j < n_occ; ++j) {
      const std::size_t ij = i * n_occ + j;
      SmoothSpatialPairDiagnostic diag{};
      diag.i = i;
      diag.j = j;
      if (options.enable_pao_domain) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const std::size_t atom = static_cast<std::size_t>(ao_atoms[mu]);
          if (d_atom[i * n_atoms + atom] >= options.pao_hi ||
              d_atom[j * n_atoms + atom] >= options.pao_hi) {
            ++diag.hard_pao_count;
            diag.hard_pao_members.push_back(mu);
          }
          if (w_pao_ij[ij][mu] > 0.0) {
            ++diag.active_pao_count;
            diag.active_pao_members.push_back(mu);
          }
        }
      } else {
        diag.hard_pao_count = nbf;
        diag.active_pao_count = nbf;
        diag.hard_pao_members.resize(nbf);
        diag.active_pao_members.resize(nbf);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          diag.hard_pao_members[mu] = mu;
          diag.active_pao_members[mu] = mu;
        }
      }
      if (options.enable_local_fitting) {
        for (std::size_t p = 0; p < naux; ++p) {
          const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
          if (d_atom[i * n_atoms + atom] >= options.fit_hi ||
              d_atom[j * n_atoms + atom] >= options.fit_hi) {
            ++diag.hard_fit_count;
            diag.hard_fit_members.push_back(p);
          }
          if (w_fit_ij[ij][p] > 0.0) {
            ++diag.active_fit_count;
            diag.active_fit_members.push_back(p);
          }
        }
      } else {
        diag.hard_fit_count = naux;
        diag.active_fit_count = naux;
        diag.hard_fit_members.resize(naux);
        diag.active_fit_members.resize(naux);
        for (std::size_t p = 0; p < naux; ++p) {
          diag.hard_fit_members[p] = p;
          diag.active_fit_members[p] = p;
        }
      }
      diag.fit_metric_rank = fit_metric_ranks[ij];
      diag.fit_metric_min_diag = fit_metric_min_diags[ij];
      diag.fit_metric_path = fit_metric_paths[ij];
      diag.pair_strength = s_pair[ij];
      diag.pair_weight = w_pair[ij];
      diag.hard_pair_kept = !options.enable_pair_screening || (s_pair[ij] >= options.pair_hi);
      diag.pno_occupations = pair_eigs[ij].values;
      diag.mp2_pno_weights.reserve(pair_eigs[ij].values.size());
      diag.cc_pno_weights.reserve(pair_eigs[ij].values.size());
      if (options.enable_pao_domain && options.use_pao_spectral_quintic) {
        for (double ev : a_pao_eigs[ij].values) {
          if (ev >= options.pao_spec_hi) ++diag.pao_gram_hard_rank;
        }
      } else {
        diag.pao_gram_hard_rank = n_vir;
      }
      for (double occ_n : pair_eigs[ij].values) {
        double wm = 1.0;
        if (options.mp2_mode == SmoothMp2Mode::FullParent) {
          wm = 1.0;
          ++diag.mp2_hard_pno_rank;
        } else if (options.mp2_mode == SmoothMp2Mode::SmoothMp2Pno) {
          if (occ_n >= mp2_n_hi) ++diag.mp2_hard_pno_rank;
          wm = quintic_smoothstep(occ_n, mp2_n_lo, mp2_n_hi);
          if (wm > 1.0e-3 && wm < 1.0 - 1.0e-3) ++diag.mp2_partial_pno_count;
        } else {
          wm = (occ_n >= mp2_n_hi) ? 1.0 : 0.0;
          if (occ_n >= mp2_n_hi) ++diag.mp2_hard_pno_rank;
        }
        diag.mp2_pno_weights.push_back(wm);
        double wc = 0.0;
        if (options.include_ccsd) {
          if (ccopts.mode == SmoothPnoMode::FullCanonical) {
            wc = 1.0;
            ++diag.cc_hard_pno_rank;
          } else if (ccopts.mode == SmoothPnoMode::SmoothQuintic) {
            if (occ_n >= cc_n_hi) ++diag.cc_hard_pno_rank;
            wc = quintic_smoothstep(occ_n, cc_n_lo, cc_n_hi);
            if (wc > 1.0e-3 && wc < 1.0 - 1.0e-3) ++diag.cc_partial_pno_count;
          } else {
            wc = (occ_n >= cc_n_hi) ? 1.0 : 0.0;
            if (occ_n >= cc_n_hi) ++diag.cc_hard_pno_rank;
          }
        }
        diag.cc_pno_weights.push_back(wc);
      }
      res.pair_diagnostics.push_back(std::move(diag));
    }
  }

  // Optional triples evaluation (forward + raw adjoints when compute_forces is enabled).
  // When a focal (T+) hook is supplied, evaluate energy first, invoke the hook for per-orbital
  // Kállay cotangent weights, and then run weighted triples adjoints for exact relaxed (T+) forces.
  SmoothTriplesHookOutput triples_out{};
  SmoothFocalTPlusHookOutput tplus_out{};
  if (triples_hook != nullptr) {
    if (!options.include_ccsd) {
      throw std::invalid_argument("SmoothLocalTriples requires include_ccsd=true");
    }
    SmoothTriplesHookInput hin{};
    hin.nbf = nbf;
    hin.n_atoms = n_atoms;
    hin.n_occ = n_occ;
    hin.n_vir = n_vir;
    hin.naux = naux;
    hin.d_atom = &d_atom;
    hin.pair_densities = &pair_densities;
    hin.w_eff = &w_eff;
    hin.b_loc = &b_loc;
    hin.f_loc = &f_loc;
    hin.t1 = &t1;
    hin.t2 = &t2;
    hin.aux_atoms = &aux_atoms;
    hin.j_ao = &ref.df.metric;
    hin.three_center_ao = &ref.df.three_center;
    hin.l_occ = &l_occ;
    hin.c_vir = &c_vir;
    hin.j_eig = &ref.j_eig;
    hin.j_kept = &ref.j_kept;
    hin.plan = &plan;
    hin.work_acc = &total_work;
    if (tplus_hook != nullptr) {
      triples_out = (*triples_hook)(hin, /*need_adjoints=*/false);
      SmoothFocalTPlusHookInput tpin{};
      tpin.hf_energy = ref.total_energy;
      tpin.nbf = nbf;
      tpin.n_mo_full = n_mo_full;
      tpin.n_occ_tot = n_occ_tot;
      tpin.n_frozen_core = n_frz;
      tpin.n_act = n_occ;
      tpin.canonical_mo_coeffs = &ref.c_mo;
      tpin.obs_overlap = &ref.one_e.overlap;
      tpin.scf_density = &scf_density;
      tpin.u_loc = &u_loc;
      tpin.orbital_mp2_energies = &orbital_mp2_energies;
      tpin.orbital_triples_energies = &triples_out.orbital_triples_energies;
      tplus_out = (*tplus_hook)(tpin, ccopts.compute_forces);
      if (ccopts.compute_forces) {
        if (tplus_out.active) {
          hin.triples_orbital_weights = &tplus_out.triples_orbital_weights;
        }
        triples_out = (*triples_hook)(hin, /*need_adjoints=*/true);
      }
    } else {
      triples_out = (*triples_hook)(hin, ccopts.compute_forces);
    }
    if (triples_summary_out != nullptr) {
      triples_summary_out->triples_energy = triples_out.triples_energy;
      triples_summary_out->orbital_triples_energies = triples_out.orbital_triples_energies;
      triples_summary_out->triples_iterations = triples_out.triples_iterations;
      triples_summary_out->triples_lambda_iterations = triples_out.triples_lambda_iterations;
      triples_summary_out->active_triple_count = triples_out.active_triple_count;
      triples_summary_out->hard_triple_count = triples_out.hard_triple_count;
      triples_summary_out->hard_tno_rank_sum = triples_out.hard_tno_rank_sum;
      triples_summary_out->partial_tno_count = triples_out.partial_tno_count;
    }
  }

  if (!ccopts.compute_forces) {
    res.contraction_work = total_work;
    return res;
  }

  // 9. Unified exact reverse-mode pullback for moving spatial domains, local fitting metric,
  //    local MP2 baseline (with optional smooth MP2-PNO filter or per-orbital (T+) weights),
  //    Pipek-Mezey CPL, and RHF CPHF!
  auto pullback_spatial_and_mp2 = [&](std::vector<double> bar_t0, std::vector<double> bar_k_sp,
                                      std::vector<double> bar_f_sp, std::vector<double> bar_w_pair,
                                      std::vector<double> bar_b_loc, std::vector<double> bar_f_loc,
                                      const std::vector<double>& bar_d_atom_extra,
                                      bool include_mp2_baseline,
                                      const std::vector<double>& mp2_orbital_weights,
                                      const std::vector<double>& bar_u_extra, double& cpl_res_out,
                                      const SmoothTriplesHookOutput* extra_ao_adj = nullptr) {
    // 9a. Direct local MP2 baseline (or per-orbital weighted MP2 cotangent for Kállay (T+)):
    //     sum_{ij} scale_ij * w_pair[ij] <2 T_mp2_eff - T_mp2_eff^T, K_sp>.
    if (include_mp2_baseline || !mp2_orbital_weights.empty()) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          const std::size_t ij = i * n_occ + j;
          const double pair_scale = mp2_orbital_weights.empty()
                                        ? 1.0
                                        : 0.5 * (mp2_orbital_weights[i] + mp2_orbital_weights[j]);
          if (pair_scale == 0.0) continue;
          const double wp = pair_scale * w_pair[ij];
          std::vector<double> bar_t_eff(vv, 0.0);
          double e_pair = 0.0;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double tab = t_mp2_eff[ij * vv + a * n_vir + b];
              const double tba = t_mp2_eff[ij * vv + b * n_vir + a];
              const double kab = k_sp[ij * vv + a * n_vir + b];
              const double kba = k_sp[ij * vv + b * n_vir + a];
              e_pair += (2.0 * tab - tba) * kab;
              bar_k_sp[ij * vv + a * n_vir + b] += wp * (2.0 * tab - tba);
              bar_t_eff[a * n_vir + b] += wp * (2.0 * kab - kba);
            }
          }
          bar_w_pair[ij] += pair_scale * e_pair;

          if (options.mp2_mode == SmoothMp2Mode::FullParent) {
            for (std::size_t ab = 0; ab < vv; ++ab) {
              bar_t0[ij * vv + ab] += bar_t_eff[ab];
            }
          } else {
            // Pull back T_mp2_eff = W_mp2 T0 W_mp2^T -> bar_t0 and bar_W_mp2 -> bar_D_ij -> bar_t0!
            std::vector<double> tmp1(vv, 0.0), bt0_loc(vv, 0.0);
            tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, w_mp2[ij].data(), bar_t_eff.data(),
                             tmp1.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), w_mp2[ij].data(),
                             bt0_loc.data(), 1.0, 0.0, plan);
            for (std::size_t ab = 0; ab < vv; ++ab) bar_t0[ij * vv + ab] += bt0_loc[ab];

            // bar_W_mp2 = bar_t_eff W_mp2 T0^T + bar_t_eff^T W_mp2 T0.
            std::vector<double> bar_w_mp2(vv, 0.0), wt0(vv, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_mp2[ij].data(), t0.data() + ij * vv,
                             wt0.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, bar_t_eff.data(), wt0.data(),
                             bar_w_mp2.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, bar_t_eff.data(), wt0.data(),
                             bar_w_mp2.data(), 1.0, 1.0, plan);
            // Wait: check second term of Tr(bar_t^T W T0 W^T):
            //   left W:  bar_t W T0^T
            //   right W: bar_t^T W T0  (both use W T0, wait left uses T0 W^T = (W T0^T)^T!).
            // Recompute left term cleanly: tmp_l = bar_t_eff @ W_mp2 @ T0^T -> bar_t_eff @ (T0 @
            // W_mp2^T)^T!
            std::fill(bar_w_mp2.begin(), bar_w_mp2.end(), 0.0);
            std::vector<double> t0_wt(vv, 0.0);
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t0.data() + ij * vv, w_mp2[ij].data(),
                             t0_wt.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, bar_t_eff.data(), t0_wt.data(),
                             bar_w_mp2.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, bar_t_eff.data(), wt0.data(),
                             bar_w_mp2.data(), 1.0, 1.0, plan);

            if (!ccopts.omit_filter_response_for_test) {
              const auto bar_d =
                  frechet_filter_vjp(pair_eigs[ij], bar_w_mp2, n_vir, mp2_n_lo, mp2_n_hi, plan);
              const double inv_sym = (i == j) ? 0.5 : 1.0;
              pno_aot::smooth_pno_pair_density_vjp_Inputs pvin{bar_d.data(), &inv_sym,
                                                               t0.data() + ij * vv};
              const auto pvout = pno_aot::run_smooth_pno_pair_density_vjp_cpu(
                  n_vir, pvin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
              total_work += pno_aot::smooth_pno_pair_density_vjp_contraction_work(n_vir);
              for (std::size_t ab = 0; ab < vv; ++ab) bar_t0[ij * vv + ab] += pvout.bar_t[ab];
            }
          }
        }
      }
    }

    std::vector<double> bar_u(oo, 0.0);
    if (!bar_u_extra.empty()) {
      for (std::size_t k = 0; k < oo; ++k) bar_u[k] += bar_u_extra[k];
    }
    std::vector<double> bar_eps(n_mo_full, 0.0);
    std::vector<double> bar_b_can;
    if (!bar_b_loc.empty()) {
      bar_b_can.assign(naux * n_mo_full * n_mo_full, 0.0);
      std::vector<double> bar_b_can_act(n_mo * n_mo, 0.0);
      std::vector<double> bar_rmo(n_mo * n_mo, 0.0), tmp(n_mo * n_mo, 0.0), bbl_s(n_mo * n_mo, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bc = b_can_act.data() + p * n_mo * n_mo;
        const double* bbl = bar_b_loc.data() + p * n_mo * n_mo;
        for (std::size_t r = 0; r < n_mo; ++r) {
          for (std::size_t s = 0; s < n_mo; ++s) {
            bbl_s[r * n_mo + s] = bbl[r * n_mo + s] + bbl[s * n_mo + r];
          }
        }
        tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bc, r_mo.data(), tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp.data(), bbl_s.data(), bar_rmo.data(), 1.0,
                         1.0, plan);
        tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, r_mo.data(), bbl, tmp.data(), 1.0, 0.0, plan);
        std::fill(bar_b_can_act.begin(), bar_b_can_act.end(), 0.0);
        tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp.data(), r_mo.data(), bar_b_can_act.data(),
                         1.0, 0.0, plan);
        double* bbc_full = bar_b_can.data() + p * n_mo_full * n_mo_full;
        for (std::size_t r = 0; r < n_mo; ++r) {
          const std::size_t fr = full_mo_idx(r);
          for (std::size_t s = 0; s < n_mo; ++s) {
            bbc_full[fr * n_mo_full + full_mo_idx(s)] += bar_b_can_act[r * n_mo + s];
          }
        }
      }
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          bar_u[i * n_occ + j] += bar_rmo[i * n_mo + j];
        }
      }
    }
    if (!bar_f_loc.empty()) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            const double bf = bar_f_loc[i * n_mo + j];
            bar_eps[n_frz + k] += u_loc[k * n_occ + i] * bf * u_loc[k * n_occ + j];
            bar_u[k * n_occ + i] +=
                ref.eps[n_frz + k] * u_loc[k * n_occ + j] * (bf + bar_f_loc[j * n_mo + i]);
          }
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        bar_eps[n_occ_tot + a] += bar_f_loc[(n_occ + a) * n_mo + (n_occ + a)];
      }
    }

    // 9b. Pull back bar_t0 through T0 = U^T T_can U -> K_can / denom -> K_can = U K_sp U^T.
    {
      std::vector<double> t_can_r(oo * vv, 0.0);
      for (std::size_t k = 0; k < n_occ; ++k) {
        tensor::cpu_gemm('T', 'N', n_occ, vv, n_occ, u_loc.data(), t_can.data() + k * n_occ * vv,
                         t_can_r.data() + k * n_occ * vv, 1.0, 0.0, plan);
      }
      tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ * vv, t_can_r.data(), bar_t0.data(),
                       bar_u.data(), 1.0, 1.0, plan);
      for (std::size_t i = 0; i < n_occ; ++i) {
        tensor::cpu_gemm('N', 'T', n_occ, n_occ, vv, t0_half.data() + i * n_occ * vv,
                         bar_t0.data() + i * n_occ * vv, bar_u.data(), 1.0, 1.0, plan);
      }

      std::vector<double> bar_t0_h(oo * vv, 0.0), bar_t_can(oo * vv, 0.0);
      tensor::cpu_gemm('N', 'N', n_occ, n_occ * vv, n_occ, u_loc.data(), bar_t0.data(),
                       bar_t0_h.data(), 1.0, 0.0, plan);
      for (std::size_t k = 0; k < n_occ; ++k) {
        tensor::cpu_gemm('N', 'N', n_occ, vv, n_occ, u_loc.data(), bar_t0_h.data() + k * n_occ * vv,
                         bar_t_can.data() + k * n_occ * vv, 1.0, 0.0, plan);
      }

      std::vector<double> bar_k_can(oo * vv, 0.0);
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t l = 0; l < n_occ; ++l) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t idx = (k * n_occ + l) * vv + a * n_vir + b;
              const double bt = bar_t_can[idx];
              const double denom = ref.eps[n_frz + k] + ref.eps[n_frz + l] -
                                   ref.eps[n_occ_tot + a] - ref.eps[n_occ_tot + b];
              const double inv_d = 1.0 / denom;
              bar_k_can[idx] = bt * inv_d;
              const double bar_den = -bt * t_can[idx] * inv_d;
              bar_eps[n_frz + k] += bar_den;
              bar_eps[n_frz + l] += bar_den;
              bar_eps[n_occ_tot + a] -= bar_den;
              bar_eps[n_occ_tot + b] -= bar_den;
            }
          }
        }
      }

      // Pull back K_can = U K_sp U^T -> bar_u and bar_k_sp!
      std::vector<double> bk_r(oo * vv, 0.0);
      for (std::size_t k = 0; k < n_occ; ++k) {
        tensor::cpu_gemm('T', 'N', n_occ, vv, n_occ, u_loc.data(),
                         bar_k_can.data() + k * n_occ * vv, bk_r.data() + k * n_occ * vv, 1.0, 0.0,
                         plan);
      }
      tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ * vv, bk_r.data(), k_sp.data(), bar_u.data(),
                       1.0, 1.0, plan);
      for (std::size_t k = 0; k < n_occ; ++k) {
        tensor::cpu_gemm('N', 'T', n_occ, n_occ, vv, bar_k_can.data() + k * n_occ * vv,
                         k_half.data() + k * n_occ * vv, bar_u.data(), 1.0, 1.0, plan);
      }
      std::vector<double> bk_h(oo * vv, 0.0);
      tensor::cpu_gemm('T', 'N', n_occ, n_occ * vv, n_occ, u_loc.data(), bar_k_can.data(),
                       bk_h.data(), 1.0, 0.0, plan);
      for (std::size_t i = 0; i < n_occ; ++i) {
        tensor::cpu_gemm('T', 'N', n_occ, vv, n_occ, u_loc.data(), bk_h.data() + i * n_occ * vv,
                         bar_k_sp.data() + i * n_occ * vv, 1.0, 1.0, plan);
      }
    }

    // 9c. Pull back K_sp[ij] = F_sp[ij] K_loc[ij] F_sp[ij]^T -> bar_f_sp and bar_k_loc!
    std::vector<double> bar_k_loc(oo * vv, 0.0);
    for (std::size_t ij = 0; ij < oo; ++ij) {
      if (!options.enable_pao_domain) {
        std::copy_n(bar_k_sp.data() + ij * vv, vv, bar_k_loc.data() + ij * vv);
      } else {
        const double* f = f_sp[ij].data();
        const double* bks = bar_k_sp.data() + ij * vv;
        const double* kl = k_loc.data() + ij * vv;
        std::vector<double> tmp(vv, 0.0);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, f, bks, tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp.data(), f, bar_k_loc.data() + ij * vv,
                         1.0, 0.0, plan);
        // bar_f_sp += bks @ (kl @ f^T)^T + bks^T @ (f @ kl)
        std::vector<double> kl_ft(vv, 0.0), f_kl(vv, 0.0);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, kl, f, kl_ft.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, f, kl, f_kl.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, bks, kl_ft.data(),
                         bar_f_sp.data() + ij * vv, 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, bks, f_kl.data(), bar_f_sp.data() + ij * vv,
                         1.0, 1.0, plan);
      }
    }

    // 9d. Pull back bar_k_loc through smooth local fitting metric K_fit[ij] = W M^{-1} W
    //     (or global J^+) -> bar_i_raw, bar_j_ao_extra, and bar_w_fit_i!
    std::vector<double> bar_i_raw(n_occ * naux * n_vir, 0.0);
    std::vector<double> bar_j_ao_extra(naux * naux, 0.0);
    std::vector<double> bar_w_fit_i(n_occ * n_atoms, 0.0);
    const bool truncated_global_j = !options.enable_local_fitting && (ref.j_kept.size() < naux);
    std::vector<double> bar_j_inv_global(truncated_global_j ? (naux * naux) : 0, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const std::size_t ij = i * n_occ + j;
        const double* bkl = bar_k_loc.data() + ij * vv;
        if (!options.enable_local_fitting) {
          // K_loc[ij] = I_raw[i]^T J^+ I_raw[j].
          std::vector<double> ia_bkl(naux * n_vir, 0.0);
          tensor::cpu_gemm('N', 'T', naux, n_vir, n_vir,
                           global_jinv_i_raw.data() + j * naux * n_vir, bkl,
                           bar_i_raw.data() + i * naux * n_vir, 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'N', naux, n_vir, n_vir,
                           global_jinv_i_raw.data() + i * naux * n_vir, bkl,
                           bar_i_raw.data() + j * naux * n_vir, 1.0, 1.0, plan);
          if (!truncated_global_j) {
            // Full-rank J^{-1}: bar_J -= J^{-1} I_raw[i] bkl I_raw[j]^T J^{-1}.
            tensor::cpu_gemm('N', 'N', naux, n_vir, n_vir,
                             global_jinv_i_raw.data() + i * naux * n_vir, bkl, ia_bkl.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'T', naux, naux, n_vir, ia_bkl.data(),
                             global_jinv_i_raw.data() + j * naux * n_vir, bar_j_ao_extra.data(),
                             -1.0, 1.0, plan);
          } else {
            // Truncated spectral J^+: accumulate bar_J^+ = sum_{ij} I_raw[i] bkl I_raw[j]^T and
            // apply exact Daleckii-Krein spectral pullback after the loop.
            tensor::cpu_gemm('N', 'N', naux, n_vir, n_vir, i_raw.data() + i * naux * n_vir, bkl,
                             ia_bkl.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', naux, naux, n_vir, ia_bkl.data(),
                             i_raw.data() + j * naux * n_vir, bar_j_inv_global.data(), 1.0, 1.0,
                             plan);
          }
        } else {
          const auto& fc = fit_caches[ij];
          const std::size_t m = fc.active_indices.size();
          if (m == 0) continue;
          std::vector<double> ia_act(m * n_vir, 0.0), jb_act(m * n_vir, 0.0);
          for (std::size_t r = 0; r < m; ++r) {
            const std::size_t p = fc.active_indices[r];
            std::copy_n(i_raw.data() + (i * naux + p) * n_vir, n_vir, ia_act.data() + r * n_vir);
            std::copy_n(i_raw.data() + (j * naux + p) * n_vir, n_vir, jb_act.data() + r * n_vir);
          }
          std::vector<double> k_jb(m * n_vir, 0.0), k_ia(m * n_vir, 0.0);
          std::vector<double> bar_ia(m * n_vir, 0.0), bar_jb(m * n_vir, 0.0);
          tensor::cpu_gemm('N', 'N', m, n_vir, m, fc.k_fit_act.data(), jb_act.data(), k_jb.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', m, n_vir, m, fc.k_fit_act.data(), ia_act.data(), k_ia.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', m, n_vir, n_vir, k_jb.data(), bkl, bar_ia.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'N', m, n_vir, n_vir, k_ia.data(), bkl, bar_jb.data(), 1.0, 0.0,
                           plan);
          for (std::size_t r = 0; r < m; ++r) {
            const std::size_t p = fc.active_indices[r];
            for (std::size_t a = 0; a < n_vir; ++a) {
              bar_i_raw[(i * naux + p) * n_vir + a] += bar_ia[r * n_vir + a];
              bar_i_raw[(j * naux + p) * n_vir + a] += bar_jb[r * n_vir + a];
            }
          }

          // Symmetrized bar_K_fit_act = 0.5 * (ia_act bkl jb_act^T + jb_act bkl^T ia_act^T).
          std::vector<double> ia_bkl(m * n_vir, 0.0), bk_raw(m * m, 0.0), bk_sym(m * m, 0.0);
          tensor::cpu_gemm('N', 'N', m, n_vir, n_vir, ia_act.data(), bkl, ia_bkl.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', m, m, n_vir, ia_bkl.data(), jb_act.data(), bk_raw.data(), 1.0,
                           0.0, plan);
          for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
              bk_sym[a * m + b] = 0.5 * (bk_raw[a * m + b] + bk_raw[b * m + a]);
            }
          }

          // bar_M_act = -Z_act * bk_sym * Z_act^T.
          std::vector<double> z_bk(m * m, 0.0), bar_m(m * m, 0.0);
          tensor::cpu_gemm('N', 'N', m, m, m, fc.z_act.data(), bk_sym.data(), z_bk.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', m, m, m, z_bk.data(), fc.z_act.data(), bar_m.data(), -1.0, 0.0,
                           plan);

          // bar_J[pa, pb] += w_a * bar_M[a, b] * w_b.
          for (std::size_t a = 0; a < m; ++a) {
            const std::size_t pa = fc.active_indices[a];
            for (std::size_t b = 0; b < m; ++b) {
              const std::size_t pb = fc.active_indices[b];
              bar_j_ao_extra[pa * naux + pb] += fc.w_act[a] * bar_m[a * m + b] * fc.w_act[b];
            }
          }

          // bar_w_fit_ij[P] = 2 (Z_act bk_sym)_aa + 2 (bar_M W_act J_act)_aa - 2 gamma w_a
          // bar_M_aa.
          std::vector<double> w_j(m * m, 0.0);
          for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
              w_j[a * m + b] = fc.w_act[a] * fc.j_act[a * m + b];
            }
          }
          for (std::size_t a = 0; a < m; ++a) {
            double bm_wj_aa = 0.0;
            for (std::size_t b = 0; b < m; ++b) {
              bm_wj_aa += bar_m[a * m + b] * w_j[b * m + a];
            }
            const double bw_p = 2.0 * z_bk[a * m + a] + 2.0 * bm_wj_aa -
                                2.0 * options.fit_gamma * fc.w_act[a] * bar_m[a * m + a];
            const std::size_t p = fc.active_indices[a];
            const std::size_t atom = static_cast<std::size_t>(aux_atoms[p]);
            bar_w_fit_i[i * n_atoms + atom] += bw_p * (1.0 - w_fit_i[j * n_atoms + atom]);
            bar_w_fit_i[j * n_atoms + atom] += bw_p * (1.0 - w_fit_i[i * n_atoms + atom]);
          }
        }
      }
    }
    if (truncated_global_j) {
      const auto bar_j_dk = pullback_truncated_metric_inverse(ref, bar_j_inv_global, plan);
      for (std::size_t idx = 0; idx < bar_j_ao_extra.size(); ++idx) {
        bar_j_ao_extra[idx] += bar_j_dk[idx];
      }
    }

    // 9e. Pull back bar_i_raw through I_raw[i, P, a] = sum_{mu, nu} L[mu, i] (mu nu|P) C_vir[nu, a]
    //     -> bar_l, bar_c_obs[:, n_occ_tot:], and bar_3c_ao_extra!
    std::vector<double> bar_l(nbf * n_occ, 0.0);
    std::vector<double> bar_c_obs(nbf * n_mo_full, 0.0);
    std::vector<double> bar_3c_ao_extra(nbf_sq * naux, 0.0);
    {
      std::vector<double> ao_slice(nbf_sq, 0.0);
      std::vector<double> half_v(nbf * n_vir, 0.0), half_o(nbf * n_occ, 0.0);
      std::vector<double> bir_p(ov, 0.0);
      std::vector<double> l_bir(nbf * n_vir, 0.0), bar_ao_p(nbf_sq, 0.0);
      std::vector<double> bar_cv_p(nbf * n_vir, 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          std::copy_n(bar_i_raw.data() + (i * naux + p) * n_vir, n_vir, bir_p.data() + i * n_vir);
        }
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + p];
          }
        }
        tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, ao_slice.data(), c_vir.data(), half_v.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, n_occ, n_vir, half_v.data(), bir_p.data(), bar_l.data(),
                         1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ao_slice.data(), l_occ.data(), half_o.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', nbf, n_vir, n_occ, half_o.data(), bir_p.data(), bar_cv_p.data(),
                         1.0, 0.0, plan);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            bar_c_obs[mu * n_mo_full + (n_occ_tot + a)] += bar_cv_p[mu * n_vir + a];
          }
        }
        tensor::cpu_gemm('N', 'N', nbf, n_vir, n_occ, l_occ.data(), bir_p.data(), l_bir.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, l_bir.data(), c_vir.data(), bar_ao_p.data(),
                         1.0, 0.0, plan);
        for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
          bar_3c_ao_extra[mn * naux + p] += bar_ao_p[mn];
        }
      }
    }
    if (extra_ao_adj != nullptr) {
      if (extra_ao_adj->bar_j_ao_extra.size() == bar_j_ao_extra.size()) {
        for (std::size_t k = 0; k < bar_j_ao_extra.size(); ++k) {
          bar_j_ao_extra[k] += extra_ao_adj->bar_j_ao_extra[k];
        }
      }
      if (extra_ao_adj->bar_3c_ao_extra.size() == bar_3c_ao_extra.size()) {
        for (std::size_t k = 0; k < bar_3c_ao_extra.size(); ++k) {
          bar_3c_ao_extra[k] += extra_ao_adj->bar_3c_ao_extra[k];
        }
      }
      if (extra_ao_adj->bar_l_occ_extra.size() == bar_l.size()) {
        for (std::size_t k = 0; k < bar_l.size(); ++k) {
          bar_l[k] += extra_ao_adj->bar_l_occ_extra[k];
        }
      }
      if (extra_ao_adj->bar_c_vir_extra.size() == nbf * n_vir) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            bar_c_obs[mu * n_mo_full + (n_occ_tot + a)] +=
                extra_ao_adj->bar_c_vir_extra[mu * n_vir + a];
          }
        }
      }
    }

    // 9f. Pull back bar_f_sp through PAO spectral filter + AOT smooth_spatial_pao_gram_vjp
    //     -> bar_w_pao_i, bar_u_v -> (bar_c_obs[:, n_occ:], bar_s_ao via S^{1/2} Frechet)!
    std::vector<double> bar_w_pao_i(n_occ * nbf, 0.0);
    std::vector<double> bar_u_v(nbf * n_vir, 0.0);
    std::vector<double> bar_s_ao(nbf_sq, 0.0);
    if (options.enable_pao_domain) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          const std::size_t ij = i * n_occ + j;
          std::vector<double> bar_a(vv, 0.0);
          if (!options.use_pao_spectral_quintic) {
            std::copy_n(bar_f_sp.data() + ij * vv, vv, bar_a.data());
          } else {
            std::vector<double> bf_ij(
                bar_f_sp.begin() + static_cast<std::ptrdiff_t>(ij * vv),
                bar_f_sp.begin() + static_cast<std::ptrdiff_t>((ij + 1) * vv));
            bar_a = frechet_filter_vjp(a_pao_eigs[ij], bf_ij, n_vir, options.pao_spec_lo,
                                       options.pao_spec_hi, plan);
          }
          const std::size_t m_ao = active_pao_idx[ij].size();
          if (m_ao == 0) continue;
          std::vector<double> uv_act(m_ao * n_vir, 0.0), w_act(m_ao, 0.0);
          for (std::size_t r = 0; r < m_ao; ++r) {
            const std::size_t mu = active_pao_idx[ij][r];
            w_act[r] = w_pao_ij[ij][mu];
            std::copy_n(u_v.data() + mu * n_vir, n_vir, uv_act.data() + r * n_vir);
          }
          sp_aot::smooth_spatial_pao_gram_vjp_Inputs gvin{bar_a.data(), uv_act.data(),
                                                          w_act.data()};
          const auto gvout = sp_aot::run_smooth_spatial_pao_gram_vjp_cpu(
              m_ao, n_vir, gvin, sp_arena.data(), sp_arena.size(), &dispatch_smooth_gemm);
          total_work += sp_aot::smooth_spatial_pao_gram_vjp_contraction_work(m_ao, n_vir);
          for (std::size_t r = 0; r < m_ao; ++r) {
            const std::size_t mu = active_pao_idx[ij][r];
            for (std::size_t a = 0; a < n_vir; ++a) {
              bar_u_v[mu * n_vir + a] += gvout.bar_u_v[r * n_vir + a];
            }
            const double bw = gvout.bar_w_pao[r];
            bar_w_pao_i[i * nbf + mu] += bw * (1.0 - w_pao_i[j * nbf + mu]);
            bar_w_pao_i[j * nbf + mu] += bw * (1.0 - w_pao_i[i * nbf + mu]);
          }
        }
      }

      // Pull back U_v = S^{1/2} C_vir -> bar_c_obs[:, n_occ_tot:] and exact S^{1/2} Frechet ->
      // bar_s_ao!
      std::vector<double> bar_cv_uv(nbf * n_vir, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, s_half.data(), bar_u_v.data(), bar_cv_uv.data(),
                       1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          bar_c_obs[mu * n_mo_full + (n_occ_tot + a)] += bar_cv_uv[mu * n_vir + a];
        }
      }
      std::vector<double> bar_sh(nbf_sq, 0.0), bar_sh_sym(nbf_sq, 0.0);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, bar_u_v.data(), c_vir.data(), bar_sh.data(), 1.0,
                       0.0, plan);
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
    }

    // 9g. Pull back (bar_w_pao_i, bar_w_fit_i, bar_w_pair, bar_d_atom_extra) -> bar_d_atom ->
    // bar_sl -> (bar_s_ao, bar_l)!
    std::vector<double> bar_d_atom(n_occ * n_atoms, 0.0);
    if (!bar_d_atom_extra.empty()) {
      for (std::size_t k = 0; k < n_occ * n_atoms; ++k) bar_d_atom[k] += bar_d_atom_extra[k];
    }
    if (options.enable_pao_domain) {
      std::vector<double> bar_w_pao_atom(n_occ * n_atoms, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const std::size_t atom = static_cast<std::size_t>(ao_atoms[mu]);
          bar_w_pao_atom[i * n_atoms + atom] += bar_w_pao_i[i * nbf + mu];
        }
        for (std::size_t atom = 0; atom < n_atoms; ++atom) {
          bar_d_atom[i * n_atoms + atom] +=
              bar_w_pao_atom[i * n_atoms + atom] *
              quintic_smoothstep_deriv(d_atom[i * n_atoms + atom], options.pao_lo, options.pao_hi);
        }
      }
    }
    if (options.enable_local_fitting) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t atom = 0; atom < n_atoms; ++atom) {
          bar_d_atom[i * n_atoms + atom] +=
              bar_w_fit_i[i * n_atoms + atom] *
              quintic_smoothstep_deriv(d_atom[i * n_atoms + atom], options.fit_lo, options.fit_hi);
        }
      }
    }
    if (options.enable_pair_screening) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          const double bs =
              bar_w_pair[i * n_occ + j] *
              quintic_smoothstep_deriv(s_pair[i * n_occ + j], options.pair_lo, options.pair_hi);
          if (bs == 0.0) continue;
          for (std::size_t atom = 0; atom < n_atoms; ++atom) {
            bar_d_atom[i * n_atoms + atom] += bs * d_atom[j * n_atoms + atom];
            bar_d_atom[j * n_atoms + atom] += bs * d_atom[i * n_atoms + atom];
          }
        }
      }
    }

    std::vector<double> bar_sl(nbf * n_occ, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const std::size_t atom = static_cast<std::size_t>(ao_atoms[mu]);
      for (std::size_t i = 0; i < n_occ; ++i) {
        bar_sl[mu * n_occ + i] = 2.0 * sl[mu * n_occ + i] * bar_d_atom[i * n_atoms + atom];
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, bar_sl.data(), l_occ.data(), bar_s_ao.data(), 1.0,
                     1.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ref.one_e.overlap.data(), bar_sl.data(),
                     bar_l.data(), 1.0, 1.0, plan);

    // 9h. Pull back bar_l through L = C_occ_act * U_loc -> bar_c_obs[:, n_frz:n_occ_tot] & bar_u,
    //     then CPL!
    {
      std::vector<double> bar_co_l(nbf * n_occ, 0.0);
      tensor::cpu_gemm('N', 'T', nbf, n_occ, n_occ, bar_l.data(), u_loc.data(), bar_co_l.data(),
                       1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          bar_c_obs[mu * n_mo_full + (n_frz + i)] += bar_co_l[mu * n_occ + i];
        }
      }
      tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, c_occ_can.data(), bar_l.data(), bar_u.data(),
                       1.0, 1.0, plan);
    }
    if (do_localize) {
      cpl_res_out = pullback_cpl_pipek_mezey(pm, ref.one_e.overlap, bar_u, plan, bar_c_obs,
                                             n_mo_full, bar_s_ao, n_frz);
    }

    return assemble_rhf_cphf_and_df_gradient(ref, bar_b_can, std::move(bar_c_obs), bar_eps,
                                             std::move(bar_s_ao), bar_j_ao_extra, bar_3c_ao_extra,
                                             plan);
  };

  // Compute HF forces and standalone local MP2 baseline forces.
  const std::size_t ncoord = n_atoms * 3;
  res.hf_forces = compute_df_rhf_forces(ref, plan);
  double mp2_cpl_res = 0.0;
  const std::vector<double> empty_vec;
  const auto grad_mp2 =
      pullback_spatial_and_mp2(std::vector<double>(oo * vv, 0.0), std::vector<double>(oo * vv, 0.0),
                               std::vector<double>(oo * vv, 0.0), std::vector<double>(oo, 0.0), {},
                               {}, empty_vec, true, empty_vec, empty_vec, mp2_cpl_res);
  res.mp2_forces.assign(ncoord, 0.0);
  for (std::size_t c = 0; c < ncoord; ++c) res.mp2_forces[c] = -grad_mp2[c];
  res.cpl_residual_norm = mp2_cpl_res;

  if (!options.include_ccsd) {
    res.cc_increment_forces.assign(ncoord, 0.0);
    res.corr_forces = res.mp2_forces;
    res.total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      res.total_forces[c] = res.hf_forces[c] + res.corr_forces[c];
    }
    res.contraction_work = total_work;
    return res;
  }

  // 10. Coupled moving-domain Smooth PNO DF-CCSD Lambda & full spatial+PNO response!
  //     dE_c^{loc-CC}(T1, T2) / d(T1, T2) using moving w_pair[ij] and K_sp[ij].
  std::vector<double> de_dt1(ov, 0.0), de_dt2(oo * vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      const std::size_t ij = i * n_occ + j;
      const double wp = w_pair[ij];
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double l_g =
              wp * (2.0 * k_sp[ij * vv + a * n_vir + b] - k_sp[ij * vv + b * n_vir + a]);
          de_dt2[ij * vv + a * n_vir + b] = l_g;
          de_dt1[i * n_vir + a] += 2.0 * l_g * t1[j * n_vir + b];
        }
      }
    }
  }

  // Solve weighted Lambda system: dE_c/dT + (dF/dT)^T Lambda = 0.
  std::vector<std::vector<double>> weff_vir_diag(oo, std::vector<double>(n_vir, 0.0));
  for (std::size_t ij = 0; ij < oo; ++ij) {
    for (std::size_t p = 0; p < n_vir; ++p) {
      double e_p = 0.0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double v = weff_eigs[ij].vectors[a * n_vir + p];
        e_p += v * v * ref.eps[n_occ_tot + a];
      }
      weff_vir_diag[ij][p] = e_p;
    }
  }
  auto precondition_lam = [&](const std::vector<double>& f1, const std::vector<double>& f2,
                              std::vector<double>& dl1, std::vector<double>& dl2) {
    dl1.assign(ov, 0.0);
    dl2.assign(oo * vv, 0.0);
    std::vector<double> tmp_v(n_vir, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const std::size_t ii = i * n_occ + i;
      const double f_ii = f_loc[i * n_mo + i];
      if (!use_singles_filter) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          dl1[i * n_vir + a] = -f1[i * n_vir + a] / (ref.eps[n_occ_tot + a] - f_ii);
        }
      } else {
        tensor::cpu_gemv('T', n_vir, n_vir, weff_eigs[ii].vectors.data(), f1.data() + i * n_vir,
                         tmp_v.data(), 1.0, 0.0, plan);
        for (std::size_t p = 0; p < n_vir; ++p) {
          const double w = std::clamp(weff_eigs[ii].values[p], 0.0, 1.0);
          const double gap = std::max(0.05, weff_vir_diag[ii][p] - f_ii);
          tmp_v[p] = -tmp_v[p] / ((1.0 - w) * ccopts.kappa + w * gap);
        }
        tensor::cpu_gemv('N', n_vir, n_vir, weff_eigs[ii].vectors.data(), tmp_v.data(),
                         dl1.data() + i * n_vir, 1.0, 0.0, plan);
      }
    }
    std::vector<double> tmp(vv, 0.0), rot(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double f_ii = f_loc[i * n_mo + i];
      for (std::size_t j = 0; j < n_occ; ++j) {
        const std::size_t ij = i * n_occ + j;
        const double f_jj = f_loc[j * n_mo + j];
        const double* v_mat = weff_eigs[ij].vectors.data();
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, f2.data() + ij * vv, v_mat, tmp.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, v_mat, tmp.data(), rot.data(), 1.0, 0.0,
                         plan);
        for (std::size_t p = 0; p < n_vir; ++p) {
          const double wp = std::clamp(weff_eigs[ij].values[p], 0.0, 1.0);
          for (std::size_t q = 0; q < n_vir; ++q) {
            const double wq = std::clamp(weff_eigs[ij].values[q], 0.0, 1.0);
            const double m = wp * wq;
            const double gap =
                std::max(0.1, weff_vir_diag[ij][p] + weff_vir_diag[ij][q] - f_ii - f_jj);
            rot[p * n_vir + q] = -rot[p * n_vir + q] / ((1.0 - m) * ccopts.kappa + m * gap);
          }
        }
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, v_mat, rot.data(), tmp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), v_mat, dl2.data() + ij * vv,
                         1.0, 0.0, plan);
      }
    }
  };

  // Reusable weighted Lambda solver: rhs1 + rhs2 + (dF/dT)^T Lambda = 0.
  auto solve_weighted_lambda =
      [&](const std::vector<double>& rhs1, const std::vector<double>& rhs2,
          std::size_t& out_iters) -> std::pair<std::vector<double>, std::vector<double>> {
    double rhs_sq = 0.0;
    for (double v : rhs1) rhs_sq += v * v;
    for (double v : rhs2) rhs_sq += v * v;
    if (std::sqrt(rhs_sq) < 1.0e-15) {
      out_iters = 0;
      return {std::vector<double>(ov, 0.0), std::vector<double>(oo * vv, 0.0)};
    }
    std::vector<double> l1(ov, 0.0), l2(oo * vv, 0.0);
    precondition_lam(rhs1, rhs2, l1, l2);
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> l_diis_vecs, l_diis_errs;
    bool lam_ok = false;
    for (std::size_t iter = 1; iter <= ccopts.lambda_max_iterations; ++iter) {
      std::vector<double> bar_r1_c = l1;
      std::vector<double> bar_t1_d(ov, 0.0);
      if (use_singles_filter) {
        std::vector<double> w_lam(n_vir, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t ii = i * n_occ + i;
          tensor::cpu_gemv('N', n_vir, n_vir, w_eff[ii].data(), l1.data() + i * n_vir, w_lam.data(),
                           1.0, 0.0, plan);
          for (std::size_t a = 0; a < n_vir; ++a) {
            bar_r1_c[i * n_vir + a] = w_lam[a];
            bar_t1_d[i * n_vir + a] = ccopts.kappa * (l1[i * n_vir + a] - w_lam[a]);
          }
        }
      }
      std::vector<double> bar_r2_c(oo * vv, 0.0), bar_t2_d(oo * vv, 0.0);
      for (std::size_t ij = 0; ij < oo; ++ij) {
        pno_aot::smooth_pno_weighted_residual_vjp_Inputs vin{
            l2.data() + ij * vv, w_eff[ij].data(),   &ccopts.kappa, final_cache.r2.data() + ij * vv,
            t2.data() + ij * vv, t0.data() + ij * vv};
        const auto vout = pno_aot::run_smooth_pno_weighted_residual_vjp_cpu(
            n_vir, vin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
        total_work += pno_aot::smooth_pno_weighted_residual_vjp_contraction_work(n_vir);
        std::copy_n(vout.bar_r_ccsd, vv, bar_r2_c.data() + ij * vv);
        std::copy_n(vout.bar_t, vv, bar_t2_d.data() + ij * vv);
      }
      const auto rvjp =
          vjp_t1_dressed_ccsd_residual(n_occ, n_vir, naux, ccopts.ladder_aux_tile, t2, b_loc,
                                       final_cache, bar_r1_c, bar_r2_c, false, plan, total_work);
      std::vector<double> l_res1(ov, 0.0), l_res2(oo * vv, 0.0);
      double rsq = 0.0;
      for (std::size_t k = 0; k < ov; ++k) {
        l_res1[k] = rhs1[k] + bar_t1_d[k] + rvjp.bar_t1[k];
        rsq += l_res1[k] * l_res1[k];
      }
      for (std::size_t k = 0; k < oo * vv; ++k) {
        l_res2[k] = rhs2[k] + bar_t2_d[k] + rvjp.bar_t2[k];
        rsq += l_res2[k] * l_res2[k];
      }
      const double lnorm = std::sqrt(rsq / static_cast<double>(ov + oo * vv));
      out_iters = iter;
      if (lnorm < ccopts.lambda_tolerance) {
        lam_ok = true;
        break;
      }
      std::vector<double> dl1, dl2;
      precondition_lam(l_res1, l_res2, dl1, dl2);
      for (std::size_t k = 0; k < ov; ++k) l1[k] += dl1[k];
      for (std::size_t k = 0; k < oo * vv; ++k) l2[k] += dl2[k];
      std::vector<double> state_v(ov + oo * vv, 0.0), err_v(ov + oo * vv, 0.0);
      std::copy(l1.begin(), l1.end(), state_v.begin());
      std::copy(l2.begin(), l2.end(), state_v.begin() + static_cast<std::ptrdiff_t>(ov));
      std::copy(dl1.begin(), dl1.end(), err_v.begin());
      std::copy(dl2.begin(), dl2.end(), err_v.begin() + static_cast<std::ptrdiff_t>(ov));
      if (l_diis_vecs.size() == kMaxDiis) {
        l_diis_vecs.erase(l_diis_vecs.begin());
        l_diis_errs.erase(l_diis_errs.begin());
      }
      l_diis_vecs.push_back(std::move(state_v));
      l_diis_errs.push_back(std::move(err_v));
      extrapolate_pulay_diis(l_diis_vecs, l_diis_errs, l1, l2, ov, oo * vv);
    }
    if (!lam_ok) {
      throw std::runtime_error("SmoothSpatialDlpno weighted Lambda failed to converge");
    }
    return {std::move(l1), std::move(l2)};
  };

  auto [lam1, lam2] = solve_weighted_lambda(de_dt1, de_dt2, lambda_iters);
  res.lambda_iterations = lambda_iters;

  // Assemble CC-increment adjoints: (bar_t0_cc, bar_k_sp_cc, bar_f_sp_cc, bar_w_pair_cc, bar_b_loc,
  // bar_f_loc).
  std::vector<double> bar_r1_ccsd = lam1;
  std::vector<double> bar_w_eff(oo * vv, 0.0);
  if (use_singles_filter) {
    std::vector<double> w_lam(n_vir, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const std::size_t ii = i * n_occ + i;
      tensor::cpu_gemv('N', n_vir, n_vir, w_eff[ii].data(), lam1.data() + i * n_vir, w_lam.data(),
                       1.0, 0.0, plan);
      for (std::size_t a = 0; a < n_vir; ++a) {
        bar_r1_ccsd[i * n_vir + a] = w_lam[a];
        for (std::size_t b = 0; b < n_vir; ++b) {
          bar_w_eff[ii * vv + a * n_vir + b] +=
              lam1[i * n_vir + a] *
              (final_cache.r1[i * n_vir + b] - ccopts.kappa * t1[i * n_vir + b]);
        }
      }
    }
  }

  std::vector<double> bar_r2_ccsd(oo * vv, 0.0);
  std::vector<double> bar_t0_cc(oo * vv, 0.0);
  std::vector<double> bar_f_sp_cc(oo * vv, 0.0);
  std::vector<double> bar_w_pair_cc(oo, 0.0);
  std::vector<double> bar_k_sp_cc(oo * vv, 0.0);

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      const std::size_t ij = i * n_occ + j;
      pno_aot::smooth_pno_weighted_residual_vjp_Inputs vin{
          lam2.data() + ij * vv,           w_eff[ij].data(),    &ccopts.kappa,
          final_cache.r2.data() + ij * vv, t2.data() + ij * vv, t0.data() + ij * vv};
      const auto vout = pno_aot::run_smooth_pno_weighted_residual_vjp_cpu(
          n_vir, vin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
      total_work += pno_aot::smooth_pno_weighted_residual_vjp_contraction_work(n_vir);
      std::copy_n(vout.bar_r_ccsd, vv, bar_r2_ccsd.data() + ij * vv);
      for (std::size_t ab = 0; ab < vv; ++ab) {
        bar_t0_cc[ij * vv + ab] += vout.bar_t0[ab];
        bar_w_eff[ij * vv + ab] += vout.bar_filter[ab];
      }

      // Direct terms of E_cc_inc = E_loc_cc(T1, T2) - E_loc_cc(0, T0):
      const double wp = w_pair[ij];
      double e_inc_ij = 0.0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double tau_ab = t2[ij * vv + a * n_vir + b] + t1[i * n_vir + a] * t1[j * n_vir + b];
          const double tau_ba = t2[ij * vv + b * n_vir + a] + t1[i * n_vir + b] * t1[j * n_vir + a];
          const double t0_ab = t0[ij * vv + a * n_vir + b];
          const double t0_ba = t0[ij * vv + b * n_vir + a];
          const double d_tilde = (2.0 * tau_ab - tau_ba) - (2.0 * t0_ab - t0_ba);
          e_inc_ij += d_tilde * k_sp[ij * vv + a * n_vir + b];
          bar_k_sp_cc[ij * vv + a * n_vir + b] += wp * d_tilde;
          bar_t0_cc[ij * vv + a * n_vir + b] -=
              wp * (2.0 * k_sp[ij * vv + a * n_vir + b] - k_sp[ij * vv + b * n_vir + a]);
        }
      }
      bar_w_pair_cc[ij] += e_inc_ij;

      // Pull back bar_W_eff through AOT smooth_spatial_combine_filter_vjp:
      //   W_eff = w_pair * F_sp W_pno F_sp^T -> (bar_F_sp, bar_W_pno, bar_w_pair)!
      sp_aot::smooth_spatial_combine_filter_vjp_Inputs cvin{
          bar_w_eff.data() + ij * vv, f_sp[ij].data(), &w_pair[ij], w_pno[ij].data()};
      const auto cvout = sp_aot::run_smooth_spatial_combine_filter_vjp_cpu(
          nbf, n_vir, cvin, sp_arena.data(), sp_arena.size(), &dispatch_smooth_gemm);
      total_work += sp_aot::smooth_spatial_combine_filter_vjp_contraction_work(nbf, n_vir);
      for (std::size_t ab = 0; ab < vv; ++ab) {
        bar_f_sp_cc[ij * vv + ab] += cvout.bar_f_sp[ab];
      }
      bar_w_pair_cc[ij] += cvout.bar_w_pair[0];

      // Pull back bar_W_pno through Frechet derivative dW_pno/dD_ij and AOT pair_density_vjp!
      if (ccopts.mode == SmoothPnoMode::SmoothQuintic && !ccopts.omit_filter_response_for_test) {
        std::vector<double> bwpno(cvout.bar_w_pno, cvout.bar_w_pno + vv);
        const auto bar_d = frechet_filter_vjp(pair_eigs[ij], bwpno, n_vir, cc_n_lo, cc_n_hi, plan);
        const double inv_sym = (i == j) ? 0.5 : 1.0;
        pno_aot::smooth_pno_pair_density_vjp_Inputs pvin{bar_d.data(), &inv_sym,
                                                         t0.data() + ij * vv};
        const auto pvout = pno_aot::run_smooth_pno_pair_density_vjp_cpu(
            n_vir, pvin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
        total_work += pno_aot::smooth_pno_pair_density_vjp_contraction_work(n_vir);
        for (std::size_t ab = 0; ab < vv; ++ab) {
          bar_t0_cc[ij * vv + ab] += pvout.bar_t[ab];
        }
      }
    }
  }

  const auto full_vjp =
      vjp_t1_dressed_ccsd_residual(n_occ, n_vir, naux, ccopts.ladder_aux_tile, t2, b_loc,
                                   final_cache, bar_r1_ccsd, bar_r2_ccsd, true, plan, total_work);

  double cc_cpl_res = 0.0;
  const auto grad_cc_inc =
      pullback_spatial_and_mp2(std::move(bar_t0_cc), std::move(bar_k_sp_cc), std::move(bar_f_sp_cc),
                               std::move(bar_w_pair_cc), full_vjp.bar_b_loc, full_vjp.bar_f_loc,
                               empty_vec, false, empty_vec, empty_vec, cc_cpl_res);

  res.cpl_residual_norm = std::max(mp2_cpl_res, cc_cpl_res);
  res.cc_increment_forces.assign(ncoord, 0.0);
  res.corr_forces.assign(ncoord, 0.0);
  res.total_forces.assign(ncoord, 0.0);
  for (std::size_t c = 0; c < ncoord; ++c) {
    res.cc_increment_forces[c] = -grad_cc_inc[c];
    res.corr_forces[c] = res.mp2_forces[c] + res.cc_increment_forces[c];
    res.total_forces[c] = res.hf_forces[c] + res.corr_forces[c];
  }

  // Optional exact relaxed local triples forces (-dE_3/dR) via triples-only weighted Lambda^(3)!
  if (triples_hook != nullptr && triples_forces_out != nullptr) {
    std::size_t lam3_iters = 0;
    const auto [lam1_3, lam2_3] =
        solve_weighted_lambda(triples_out.bar_t1, triples_out.bar_t2, lam3_iters);
    std::vector<double> bar_r1_3 = lam1_3;
    std::vector<double> bar_w_eff_3 = triples_out.bar_w_eff;
    if (bar_w_eff_3.size() != oo * vv) bar_w_eff_3.assign(oo * vv, 0.0);
    if (use_singles_filter) {
      std::vector<double> w_lam(n_vir, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        const std::size_t ii = i * n_occ + i;
        tensor::cpu_gemv('N', n_vir, n_vir, w_eff[ii].data(), lam1_3.data() + i * n_vir,
                         w_lam.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          bar_r1_3[i * n_vir + a] = w_lam[a];
          for (std::size_t b = 0; b < n_vir; ++b) {
            bar_w_eff_3[ii * vv + a * n_vir + b] +=
                lam1_3[i * n_vir + a] *
                (final_cache.r1[i * n_vir + b] - ccopts.kappa * t1[i * n_vir + b]);
          }
        }
      }
    }
    std::vector<double> bar_r2_3(oo * vv, 0.0);
    std::vector<double> bar_t0_3(oo * vv, 0.0);
    std::vector<double> bar_f_sp_3(oo * vv, 0.0);
    std::vector<double> bar_w_pair_3(oo, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const std::size_t ij = i * n_occ + j;
        pno_aot::smooth_pno_weighted_residual_vjp_Inputs vin{
            lam2_3.data() + ij * vv,         w_eff[ij].data(),    &ccopts.kappa,
            final_cache.r2.data() + ij * vv, t2.data() + ij * vv, t0.data() + ij * vv};
        const auto vout = pno_aot::run_smooth_pno_weighted_residual_vjp_cpu(
            n_vir, vin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
        total_work += pno_aot::smooth_pno_weighted_residual_vjp_contraction_work(n_vir);
        std::copy_n(vout.bar_r_ccsd, vv, bar_r2_3.data() + ij * vv);
        for (std::size_t ab = 0; ab < vv; ++ab) {
          bar_t0_3[ij * vv + ab] += vout.bar_t0[ab];
          bar_w_eff_3[ij * vv + ab] += vout.bar_filter[ab];
        }

        // Pull back total bar_W_eff_3 through AOT smooth_spatial_combine_filter_vjp!
        sp_aot::smooth_spatial_combine_filter_vjp_Inputs cvin{
            bar_w_eff_3.data() + ij * vv, f_sp[ij].data(), &w_pair[ij], w_pno[ij].data()};
        const auto cvout = sp_aot::run_smooth_spatial_combine_filter_vjp_cpu(
            nbf, n_vir, cvin, sp_arena.data(), sp_arena.size(), &dispatch_smooth_gemm);
        total_work += sp_aot::smooth_spatial_combine_filter_vjp_contraction_work(nbf, n_vir);
        for (std::size_t ab = 0; ab < vv; ++ab) {
          bar_f_sp_3[ij * vv + ab] += cvout.bar_f_sp[ab];
        }
        bar_w_pair_3[ij] += cvout.bar_w_pair[0];

        std::vector<double> bar_d_tot(vv, 0.0);
        if (triples_out.bar_d_pair.size() == oo * vv) {
          for (std::size_t ab = 0; ab < vv; ++ab)
            bar_d_tot[ab] += triples_out.bar_d_pair[ij * vv + ab];
        }
        if (ccopts.mode == SmoothPnoMode::SmoothQuintic && !ccopts.omit_filter_response_for_test) {
          std::vector<double> bwpno(cvout.bar_w_pno, cvout.bar_w_pno + vv);
          const auto bar_d_pno =
              frechet_filter_vjp(pair_eigs[ij], bwpno, n_vir, cc_n_lo, cc_n_hi, plan);
          for (std::size_t ab = 0; ab < vv; ++ab) bar_d_tot[ab] += bar_d_pno[ab];
        }
        double bar_d_sq = 0.0;
        for (double v : bar_d_tot) bar_d_sq += v * v;
        if (bar_d_sq > 0.0) {
          const double inv_sym = (i == j) ? 0.5 : 1.0;
          pno_aot::smooth_pno_pair_density_vjp_Inputs pvin{bar_d_tot.data(), &inv_sym,
                                                           t0.data() + ij * vv};
          const auto pvout = pno_aot::run_smooth_pno_pair_density_vjp_cpu(
              n_vir, pvin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
          total_work += pno_aot::smooth_pno_pair_density_vjp_contraction_work(n_vir);
          for (std::size_t ab = 0; ab < vv; ++ab) bar_t0_3[ij * vv + ab] += pvout.bar_t[ab];
        }
      }
    }

    const auto vjp3 =
        vjp_t1_dressed_ccsd_residual(n_occ, n_vir, naux, ccopts.ladder_aux_tile, t2, b_loc,
                                     final_cache, bar_r1_3, bar_r2_3, true, plan, total_work);
    std::vector<double> bar_b_loc_3 = vjp3.bar_b_loc;
    std::vector<double> bar_f_loc_3 = vjp3.bar_f_loc;
    if (triples_out.bar_b_loc.size() == bar_b_loc_3.size()) {
      for (std::size_t k = 0; k < bar_b_loc_3.size(); ++k)
        bar_b_loc_3[k] += triples_out.bar_b_loc[k];
    }
    if (triples_out.bar_f_loc.size() == bar_f_loc_3.size()) {
      for (std::size_t k = 0; k < bar_f_loc_3.size(); ++k)
        bar_f_loc_3[k] += triples_out.bar_f_loc[k];
    }

    double t3_cpl_res = 0.0;
    const auto grad_3 = pullback_spatial_and_mp2(
        std::move(bar_t0_3), std::vector<double>(oo * vv, 0.0), std::move(bar_f_sp_3),
        std::move(bar_w_pair_3), std::move(bar_b_loc_3), std::move(bar_f_loc_3),
        triples_out.bar_d_atom, false, tplus_out.active ? tplus_out.mp2_orbital_weights : empty_vec,
        tplus_out.active ? tplus_out.bar_u_loc : empty_vec, t3_cpl_res, &triples_out);
    res.cpl_residual_norm = std::max(res.cpl_residual_norm, t3_cpl_res);
    triples_forces_out->assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      (*triples_forces_out)[c] = -grad_3[c];
    }
  }

  res.contraction_work = total_work;
  return res;
}

}  // namespace detail

}  // namespace generativeqc::local_cc
