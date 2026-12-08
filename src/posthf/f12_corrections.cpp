#include "posthf/f12_corrections.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_df_ump2_opp_cpu.hpp"
#include "f12/generated_f12_df_ump2_same_cpu.hpp"
#include "f12/generated_f12_ordinary_df_factors_cpu.hpp"
#include "f12/generated_f12_tf12_kohn_cpu.hpp"
#include "f12/generated_f12_tplus_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "response/resident_minres.hpp"
#include "response/solve.hpp"

namespace generativeqc::f12 {
namespace {

std::vector<double> symmetric_overlap_inv_sqrt_local(std::span<const double> overlap,
                                                     std::size_t nbf, double eigenvalue_threshold,
                                                     const tensor::CpuLinalgPlan& plan) {
  if (nbf == 0 || overlap.size() != nbf * nbf) {
    throw std::invalid_argument("symmetric_overlap_inv_sqrt requires square nbf x nbf overlap");
  }
  std::vector<double> sym(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      sym[i * nbf + j] = 0.5 * (overlap[i * nbf + j] + overlap[j * nbf + i]);
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(std::move(sym), nbf, plan);
  std::vector<double> scaled(nbf * nbf, 0.0);
  for (std::size_t k = 0; k < nbf; ++k) {
    if (eig.values[k] <= eigenvalue_threshold) {
      continue;
    }
    const double weight = 1.0 / std::sqrt(eig.values[k]);
    for (std::size_t i = 0; i < nbf; ++i) {
      scaled[i * nbf + k] = eig.vectors[i * nbf + k] * weight;
    }
  }
  std::vector<double> inv_sqrt(nbf * nbf, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, scaled.data(), eig.vectors.data(), inv_sqrt.data(), 1.0,
                   0.0, plan);
  return inv_sqrt;
}

double orthonormal_commutator_norm_local(std::span<const double> fock,
                                         std::span<const double> density,
                                         std::span<const double> overlap,
                                         std::span<const double> sym_inv_sqrt, std::size_t nbf,
                                         const tensor::CpuLinalgPlan& plan) {
  if (nbf == 0 || fock.size() != nbf * nbf || density.size() != nbf * nbf ||
      overlap.size() != nbf * nbf || sym_inv_sqrt.size() != nbf * nbf) {
    throw std::invalid_argument("orthonormal_commutator_norm matrix size mismatch");
  }
  std::vector<double> fd(nbf * nbf, 0.0);
  std::vector<double> fds(nbf * nbf, 0.0);
  std::vector<double> comm(nbf * nbf, 0.0);
  std::vector<double> tmp(nbf * nbf, 0.0);
  std::vector<double> ortho_comm(nbf * nbf, 0.0);

  tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fock.data(), density.data(), fd.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fd.data(), overlap.data(), fds.data(), 1.0, 0.0, plan);
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      comm[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
    }
  }
  tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, comm.data(), sym_inv_sqrt.data(), tmp.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, sym_inv_sqrt.data(), tmp.data(), ortho_comm.data(), 1.0,
                   0.0, plan);

  double max_val = 0.0;
  for (double v : ortho_comm) {
    max_val = std::max(max_val, std::abs(v));
  }
  return max_val;
}

thread_local const tensor::CpuLinalgPlan* g_corr_linalg_plan = nullptr;

class ScopedCorrLinalgPlan {
 public:
  explicit ScopedCorrLinalgPlan(const tensor::CpuLinalgPlan& plan) noexcept
      : prev_(g_corr_linalg_plan) {
    g_corr_linalg_plan = &plan;
  }
  ~ScopedCorrLinalgPlan() noexcept { g_corr_linalg_plan = prev_; }
  ScopedCorrLinalgPlan(const ScopedCorrLinalgPlan&) = delete;
  ScopedCorrLinalgPlan& operator=(const ScopedCorrLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* prev_;
};

void dispatch_corr_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                        double alpha, const double* a, std::size_t lda, const double* b,
                        std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_corr_linalg_plan != nullptr ? *g_corr_linalg_plan : default_plan;
    tensor::cpu_gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k, a, b, c, alpha, beta, plan);
    return;
  }
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        const double av = trans_a ? a[p * lda + i] : a[i * lda + p];
        const double bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
        acc += av * bv;
      }
      c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * acc;
    }
  }
}

bool solve_linear_system(std::vector<double> a, std::vector<double>& b, std::size_t n) {
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double cand = std::abs(a[row * n + col]);
      if (cand > best) {
        best = cand;
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < 1.0e-14) {
      return false;
    }
    if (pivot != col) {
      for (std::size_t j = col; j < n; ++j) {
        std::swap(a[col * n + j], a[pivot * n + j]);
      }
      std::swap(b[col], b[pivot]);
    }
    const double diag = a[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = a[row * n + col] / diag;
      a[row * n + col] = 0.0;
      for (std::size_t j = col + 1; j < n; ++j) {
        a[row * n + j] -= factor * a[col * n + j];
      }
      b[row] -= factor * b[col];
    }
  }
  for (std::size_t row = n; row-- > 0;) {
    double sum = b[row];
    for (std::size_t j = row + 1; j < n; ++j) {
      sum -= a[row * n + j] * b[j];
    }
    b[row] = sum / a[row * n + row];
    if (!std::isfinite(b[row])) {
      return false;
    }
  }
  return true;
}

double vec_dot(std::span<const double> a, std::span<const double> b) {
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

integrals::DensityFittingMetricFactor build_metric_spectral(const std::vector<double>& metric,
                                                            std::size_t naux, double rel_threshold,
                                                            bool retain_eigenpairs,
                                                            const tensor::CpuLinalgPlan& plan) {
  if (naux == 0) {
    throw std::invalid_argument("DF Coulomb metric requires non-empty auxiliary basis");
  }
  // Use the shared RI whitener (#3529): tries symmetric J^{-1/2} at rel_threshold first,
  // verifies ||W J W^T - I||_max <= 2e-7, and retries full-rank ill-conditioned SPD
  // metrics (e.g., Al aug-cc-pwCVTZ-RIFIT, cond(J) ~ 3e10) via inverse Cholesky W = L^{-1}
  // at cutoff = 1e-12 while remaining fail-closed on truly rank-deficient metrics.
  // When forces are requested and symmetric whitening succeeds, reuse the exact same
  // eigenpairs returned by the whitener (no duplicate eigensolve; none stored for Cholesky).
  if (rel_threshold <= 1.0e-10) {
    return integrals::factor_density_fitting_metric_ri_whitener(
        metric, naux, rel_threshold, /*retry_relative_threshold=*/1.0e-12,
        /*residual_tolerance=*/2.0e-7, retain_eigenpairs, plan);
  }
  return integrals::factor_density_fitting_metric(metric, naux, rel_threshold);
}

// Accumulate exact nuclear derivative of `sum_{P, mu, nu} y_b[P, mu, nu] * dB[P, mu, nu]`
// where B = W A^T, via the shared full-rank RI whitener pullback (symmetric Daleckii-Krein
// for W = J^{-1/2} or exact inverse-Cholesky pullback for W = L^{-1}) or cutoff-aware
// spectral metric response when explicit truncation (> 1e-10) or an unresolved cutoff applies,
// streaming directly through the weighted DF derivative owner.
void accumulate_df_b_derivative(const core::System& obs_system, const core::System& df_aux_system,
                                const std::vector<double>& y_b, const std::vector<double>& raw_a,
                                const std::vector<double>& metric,
                                const integrals::DensityFittingMetricFactor& j_spec,
                                double metric_relative_threshold, std::size_t nbf,
                                std::vector<double>& grad, const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = j_spec.dimension;
  const std::size_t nbf_sq = nbf * nbf;

  // 1. bar_A[Q, mu, nu] = sum_P W[P, Q] * y_b[P, mu, nu] = (W^T Y_B)[Q, mu, nu].
  std::vector<double> bar_a(naux * nbf_sq, 0.0);
  tensor::cpu_gemm(j_spec.used_inverse_cholesky ? 'T' : 'N', 'N', naux, nbf_sq, naux,
                   j_spec.inverse_square_root.data(), y_b.data(), bar_a.data(), 1.0, 0.0, plan);

  // 2. bar_W[P, Q] = sum_{mu, nu} y_b[P, mu, nu] * raw_a[mu, nu, Q].
  std::vector<double> bar_w(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'N', naux, naux, nbf_sq, y_b.data(), raw_a.data(), bar_w.data(), 1.0, 0.0,
                   plan);

  const auto bar_j =
      (j_spec.effective_rank == naux && j_spec.response_valid &&
       (j_spec.used_inverse_cholesky || !j_spec.eigenvalues.empty()))
          ? integrals::density_fitting_ri_whitener_response(j_spec, bar_w, plan)
          : integrals::density_fitting_metric_response(
                metric, j_spec.inverse_square_root, bar_w, naux, metric_relative_threshold,
                tensor::SymmetricMatrixFunction::inverse_sqrt);

  // 3. Transpose bar_A from [Q, mu*nu] to public three-center layout [mu*nu, Q] and contract
  //    directly through the weighted DF derivative owner (no coordinate-major dA/dR tensor).
  std::vector<double> bar_a_ao_aux(nbf_sq * naux, 0.0);
  for (std::size_t q = 0; q < naux; ++q) {
    const double* src = bar_a.data() + q * nbf_sq;
    for (std::size_t ij = 0; ij < nbf_sq; ++ij) {
      bar_a_ao_aux[ij * naux + q] = src[ij];
    }
  }
  const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
      obs_system, df_aux_system, bar_j, bar_a_ao_aux);
  for (std::size_t coord = 0; coord < grad.size(); ++coord) {
    grad[coord] += df_grad[coord];
  }
}

struct ConvergedDfRhfReference {
  double hf_energy{0.0};
  std::size_t nbf{0};
  std::size_t n_mo{0};
  std::size_t n_occ{0};
  std::size_t naux{0};
  std::size_t scf_iterations{0};
  std::vector<double> c_mo;  // [nbf, n_mo]
  std::vector<double> eps;   // [n_mo]
  std::vector<double> d_hf;  // [nbf, nbf] = C_occ C_occ^T (spin-orbital density, trace = n_occ)
  std::vector<double> b_ao;  // [naux, nbf * nbf]
  std::vector<double> b_mo;  // [naux, n_mo * n_mo]
  integrals::DensityFittingMetricFactor j_spec;
  double metric_relative_threshold{1.0e-10};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::vector<double> hf_forces;  // [ncoord], -dE_HF/dR
};

ConvergedDfRhfReference solve_closed_shell_df_rhf_with_hcore(
    const core::System& obs_system, const core::System& df_aux_system,
    const integrals::DensityFittingIntegralData& df, std::size_t nbf, double nuclear_repulsion,
    const std::vector<double>& nuclear_repulsion_deriv, const std::vector<double>& overlap,
    const std::vector<double>& overlap_deriv, const std::vector<double>& hcore,
    const std::vector<double>& hcore_deriv, const F12CorrectionOptions& options) {
  if (obs_system.multiplicity != 1) {
    throw std::invalid_argument("closed-shell DF-MP2 ΔCV/ΔSR driver requires multiplicity=1");
  }
  if (!std::isfinite(options.metric_relative_threshold) ||
      options.metric_relative_threshold < 0.0 || options.metric_relative_threshold >= 1.0) {
    throw std::invalid_argument("metric_relative_threshold must be finite and in [0, 1)");
  }
  int ionic_sum = 0;
  for (const auto& atom : obs_system.atoms) {
    ionic_sum += atom.ionic_charge();
  }
  const int n_elec =
      obs_system.electron_count > 0 ? obs_system.electron_count : (ionic_sum - obs_system.charge);
  if (n_elec <= 0 || (n_elec % 2) != 0) {
    throw std::invalid_argument("closed-shell DF-MP2 requires a positive even electron count");
  }
  const std::size_t n_occ = static_cast<std::size_t>(n_elec / 2);
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  const auto& plan = options.linalg_plan;

  ConvergedDfRhfReference ref;
  ref.nbf = nbf;
  ref.n_occ = n_occ;
  ref.naux = naux;
  ref.metric_relative_threshold = options.metric_relative_threshold;
  ref.j_spec = build_metric_spectral(df.metric, naux, options.metric_relative_threshold,
                                     options.compute_forces, plan);

  // Build S^{-1/2} for commutator check and canonical orthogonalizer X for SCF.
  const auto sym_inv_sqrt = symmetric_overlap_inv_sqrt_local(overlap, nbf, 1.0e-10, plan);
  const auto s_eig = tensor::cpu_symmetric_eigen(overlap, nbf, plan);
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] > 1.0e-10) kept.push_back(k);
  }
  const std::size_t n_mo = kept.size();
  if (n_mo <= n_occ) {
    throw std::invalid_argument("insufficient virtual orbitals in DF-RHF reference");
  }
  if (options.compute_forces && n_mo < nbf) {
    throw std::runtime_error(
        "DF-RHF analytic forces with discarded overlap modes are unsupported "
        "(retained-space rotation contribution would be omitted)");
  }
  ref.n_mo = n_mo;
  std::vector<double> ortho(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  ref.b_ao.assign(naux * nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, ref.j_spec.inverse_square_root.data(),
                   df.three_center.data(), ref.b_ao.data(), 1.0, 0.0, plan);

  auto diag_fock = [&](const std::vector<double>& f, std::vector<double>& c,
                       std::vector<double>& eps) {
    std::vector<double> tmp(nbf * n_mo, 0.0), fo(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, f.data(), ortho.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), fo.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < n_mo; ++i) {
      for (std::size_t j = i + 1; j < n_mo; ++j) {
        const double sym = 0.5 * (fo[i * n_mo + j] + fo[j * n_mo + i]);
        fo[i * n_mo + j] = sym;
        fo[j * n_mo + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(fo), n_mo, plan);
    eps = eig.values;
    c.assign(nbf * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c.data(), 1.0,
                     0.0, plan);
  };

  auto build_d = [&](const std::vector<double>& c, std::vector<double>& c_occ,
                     std::vector<double>& d) {
    c_occ.assign(nbf * n_occ, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        c_occ[mu * n_occ + i] = c[mu * n_mo + i];
      }
    }
    d.assign(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
  };

  std::vector<double> c_mo, eps, c_occ, d_hf;
  if (!options.initial_density.empty()) {
    if (options.initial_density.size() != nbf_sq) {
      throw std::invalid_argument("F12 correction warm-start initial_density size mismatch");
    }
    // Build initial Fock matrix directly from the supplied AO spin-orbital density D
    // (trace(D S) = n_occ), then diagonalize to obtain an orthonormal starting determinant.
    std::vector<double> aux0(naux, 0.0), j0(nbf_sq, 0.0), k0(nbf_sq, 0.0), tmp0(nbf_sq, 0.0);
    tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), options.initial_density.data(),
                     aux0.data(), 2.0, 0.0, plan);
    tensor::cpu_gemv('T', naux, nbf_sq, ref.b_ao.data(), aux0.data(), j0.data(), 1.0, 0.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, options.initial_density.data(), tmp0.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp0.data(), bp, k0.data(), 1.0, 1.0, plan);
    }
    std::vector<double> f0(nbf_sq, 0.0);
    for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
      f0[idx] = hcore[idx] + j0[idx] - k0[idx];
    }
    diag_fock(f0, c_mo, eps);
    build_d(c_mo, c_occ, d_hf);
  } else {
    diag_fock(hcore, c_mo, eps);
    build_d(c_mo, c_occ, d_hf);
  }

  constexpr std::size_t kMaxDiis = 8;
  constexpr std::size_t kMaxStabilityRestarts = 6;
  std::vector<double> aux_vec(naux, 0.0), j_mat(nbf_sq, 0.0), k_mat(nbf_sq, 0.0);
  std::vector<double> half_k(nbf * n_occ, 0.0), fock(nbf_sq, 0.0);
  std::vector<double> half_mo(nbf * n_mo, 0.0);
  ref.b_mo.assign(naux * n_mo * n_mo, 0.0);

  for (std::size_t stab_attempt = 0;; ++stab_attempt) {
    std::vector<std::vector<double>> diis_f, diis_e;
    double prev_e = std::numeric_limits<double>::quiet_NaN();
    bool converged = false;

    for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
      tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), d_hf.data(), aux_vec.data(), 2.0, 0.0,
                       plan);
      tensor::cpu_gemv('T', naux, nbf_sq, ref.b_ao.data(), aux_vec.data(), j_mat.data(), 1.0, 0.0,
                       plan);
      std::fill(k_mat.begin(), k_mat.end(), 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bp = ref.b_ao.data() + p * nbf_sq;
        tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, bp, c_occ.data(), half_k.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, half_k.data(), half_k.data(), k_mat.data(), 1.0,
                         1.0, plan);
      }
      double elec = 0.0;
      for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
        fock[idx] = hcore[idx] + j_mat[idx] - k_mat[idx];
        elec += d_hf[idx] * (hcore[idx] + fock[idx]);
      }
      const double energy = nuclear_repulsion + elec;
      const double comm =
          orthonormal_commutator_norm_local(fock, d_hf, overlap, sym_inv_sqrt, nbf, plan);
      const double de = std::isfinite(prev_e) ? std::abs(energy - prev_e) : 1.0;
      prev_e = energy;

      if (iter > 1 && de < options.scf_energy_tolerance &&
          comm < options.scf_commutator_tolerance) {
        std::vector<double> c_cand, eps_cand, c_occ_cand, d_cand;
        diag_fock(fock, c_cand, eps_cand);
        build_d(c_cand, c_occ_cand, d_cand);
        // Verify the stationary density matches the aufbau occupied projector of the Fock matrix
        // so we never return an energy evaluated on a different occupation than c_mo / d_hf.
        double max_d_diff = 0.0;
        for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
          max_d_diff = std::max(max_d_diff, std::abs(d_cand[idx] - d_hf[idx]));
        }
        const double aufbau_tol = std::max(1.0e-9, 10.0 * options.scf_commutator_tolerance);
        if (std::isfinite(max_d_diff) && max_d_diff <= aufbau_tol) {
          c_mo = std::move(c_cand);
          eps = std::move(eps_cand);
          c_occ = std::move(c_occ_cand);
          d_hf = std::move(d_cand);
          ref.hf_energy = energy;
          ref.scf_iterations += iter;
          converged = true;
          break;
        }
      }

      // Orthonormal commutator error vector for diagonal-normalized Pulay DIIS.
      std::vector<double> fd(nbf_sq, 0.0), fds(nbf_sq, 0.0), cm(nbf_sq, 0.0), t1(nbf_sq, 0.0),
          err(nbf_sq, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fock.data(), d_hf.data(), fd.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fd.data(), overlap.data(), fds.data(), 1.0, 0.0,
                       plan);
      for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t j = 0; j < nbf; ++j) {
          cm[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, cm.data(), sym_inv_sqrt.data(), t1.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, sym_inv_sqrt.data(), t1.data(), err.data(), 1.0,
                       0.0, plan);
      if (diis_f.size() == kMaxDiis) {
        diis_f.erase(diis_f.begin());
        diis_e.erase(diis_e.begin());
      }
      diis_f.push_back(fock);
      diis_e.push_back(std::move(err));

      std::vector<double> f_use = fock;
      if (diis_f.size() >= 2) {
        const std::size_t m = diis_f.size();
        const std::size_t dim = m + 1;
        std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = i; j < m; ++j) {
            const double dot = vec_dot(diis_e[i], diis_e[j]);
            bmat[i * dim + j] = dot;
            bmat[j * dim + i] = dot;
          }
          max_diag = std::max(max_diag, std::abs(bmat[i * dim + i]));
        }
        const double inv_scale = (max_diag > 1.0e-30) ? (1.0 / max_diag) : 1.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
          bmat[i * dim + m] = -1.0;
          bmat[m * dim + i] = -1.0;
        }
        rhs[m] = -1.0;
        if (solve_linear_system(bmat, rhs, dim)) {
          std::fill(f_use.begin(), f_use.end(), 0.0);
          for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t k = 0; k < nbf_sq; ++k) f_use[k] += rhs[i] * diis_f[i][k];
          }
        }
      }
      diag_fock(f_use, c_mo, eps);
      build_d(c_mo, c_occ, d_hf);
    }
    if (!converged) {
      throw std::runtime_error("closed-shell DF-RHF failed to converge in F12 correction driver");
    }

    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_mo.data(), half_mo.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_mo.data(), half_mo.data(),
                       ref.b_mo.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
    }

    if (!options.enforce_internal_stability) {
      break;
    }
    scf::UhfStabilityOptions stab_opts = options.stability_options;
    stab_opts.linalg_plan = plan;
    const auto stab =
        scf::check_df_rhf_internal_stability(naux, n_mo, n_occ, eps, ref.b_mo, stab_opts);
    ref.internal_stability = stab;
    ref.stability_restarts = stab_attempt;
    if (stab.status != scf::OrbitalStabilityStatus::Unstable ||
        stab_attempt >= kMaxStabilityRestarts || stab.lowest_eigenvector.empty()) {
      break;
    }
    auto eval_rhf_energy = [&](const std::vector<double>& c_try) {
      std::vector<double> co_try, d_try;
      build_d(c_try, co_try, d_try);
      std::vector<double> av(naux, 0.0), jm(nbf_sq, 0.0), km(nbf_sq, 0.0);
      std::vector<double> hk(nbf * n_occ, 0.0);
      tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), d_try.data(), av.data(), 2.0, 0.0, plan);
      tensor::cpu_gemv('T', naux, nbf_sq, ref.b_ao.data(), av.data(), jm.data(), 1.0, 0.0, plan);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bp = ref.b_ao.data() + p * nbf_sq;
        tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, bp, co_try.data(), hk.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, hk.data(), hk.data(), km.data(), 1.0, 1.0,
                         plan);
      }
      double el = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        el += d_try[k] * (2.0 * hcore[k] + jm[k] - km[k]);
      }
      return nuclear_repulsion + el;
    };
    bool stepped_down = false;
    for (double step : {0.35, 0.15, 0.05}) {
      auto c_rot = scf::rotate_mo_coefficients_orthogonal(c_mo, nbf, n_mo, n_occ,
                                                          stab.lowest_eigenvector, step, plan);
      if (eval_rhf_energy(c_rot) < ref.hf_energy - 1.0e-12) {
        c_mo = std::move(c_rot);
        build_d(c_mo, c_occ, d_hf);
        stepped_down = true;
        break;
      }
    }
    if (!stepped_down) {
      break;
    }
  }

  ref.c_mo = std::move(c_mo);
  ref.eps = std::move(eps);
  ref.d_hf = std::move(d_hf);

  if (options.compute_forces) {
    const std::size_t ncoord = obs_system.atoms.size() * 3;
    std::vector<double> grad(nuclear_repulsion_deriv.begin(), nuclear_repulsion_deriv.end());

    // Energy-weighted density W_hf[mu, nu] = sum_i eps_i C[mu, i] C[nu, i].
    std::vector<double> w_hf(nbf_sq, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double ei = ref.eps[i];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double cm = ei * ref.c_mo[mu * n_mo + i];
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          w_hf[mu * nbf + nu] += cm * ref.c_mo[nu * n_mo + i];
        }
      }
    }
    for (std::size_t c = 0; c < ncoord; ++c) {
      const double* dh = hcore_deriv.data() + c * nbf_sq;
      const double* ds = overlap_deriv.data() + c * nbf_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        acc += 2.0 * ref.d_hf[k] * dh[k] - 2.0 * w_hf[k] * ds[k];
      }
      grad[c] += acc;
    }

    // Two-electron DF HF gradient: E_2e = 2 sum_P (B_P · D)^2 - sum_P Tr((D B_P)^2).
    // Derivative wrt B_P[mu, nu]: Y_hf[P, mu, nu] = 4 (B_P · D) D[mu, nu] - 2 (D B_P D)[mu, nu].
    std::vector<double> q_p(naux, 0.0);
    tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), ref.d_hf.data(), q_p.data(), 1.0, 0.0,
                     plan);
    std::vector<double> y_hf(naux * nbf_sq, 0.0);
    std::vector<double> db(nbf_sq, 0.0), dbd(nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_hf.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), ref.d_hf.data(), dbd.data(), 1.0, 0.0,
                       plan);
      double* yp = y_hf.data() + p * nbf_sq;
      const double four_q = 4.0 * q_p[p];
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        yp[k] = four_q * ref.d_hf[k] - 2.0 * dbd[k];
      }
    }
    accumulate_df_b_derivative(obs_system, df_aux_system, y_hf, df.three_center, df.metric,
                               ref.j_spec, ref.metric_relative_threshold, nbf, grad, plan);

    ref.hf_forces.resize(ncoord);
    for (std::size_t c = 0; c < ncoord; ++c) {
      ref.hf_forces[c] = -grad[c];
    }
  }
  return ref;
}

struct DfMp2StateResult {
  double corr_energy{0.0};
  std::vector<double> corr_forces;  // [ncoord], -dE_MP2/dR
};

// Build sorted active occupied indices as the complement of `frozen_occ` in `[0, n_occ)`.
std::vector<std::size_t> build_active_from_frozen_occ(std::size_t n_occ,
                                                      const std::vector<std::size_t>& frozen_occ,
                                                      bool allow_empty, const char* label) {
  std::vector<bool> is_frozen(n_occ, false);
  for (std::size_t f : frozen_occ) {
    if (f >= n_occ) {
      throw std::invalid_argument(std::string(label) + ": frozen orbital index out of range");
    }
    if (is_frozen[f]) {
      throw std::invalid_argument(std::string(label) + ": duplicate frozen orbital index");
    }
    is_frozen[f] = true;
  }
  std::vector<std::size_t> active;
  active.reserve(n_occ);
  for (std::size_t i = 0; i < n_occ; ++i) {
    if (!is_frozen[i]) active.push_back(i);
  }
  if (!allow_empty && active.empty()) {
    throw std::invalid_argument(std::string(label) +
                                ": frozen-core selection leaves zero active occupied orbitals");
  }
  return active;
}

bool is_prefix_frozen_set(const std::vector<std::size_t>& frozen_occ) {
  for (std::size_t k = 0; k < frozen_occ.size(); ++k) {
    if (frozen_occ[k] != k) return false;
  }
  return true;
}

// Per-angular-momentum (s, p, d) core spatial orbital counts for one atom under `policy` (#3588).
std::array<std::size_t, 3> core_spd_counts_for_atom(int atomic_number, int ecp_core_electrons,
                                                    F12FrozenCorePolicy policy) {
  if (atomic_number < 1) {
    throw std::invalid_argument("atomic_number must be positive");
  }
  if (ecp_core_electrons < 0 || (ecp_core_electrons % 2) != 0 ||
      ecp_core_electrons >= atomic_number) {
    throw std::invalid_argument(
        "ecp_core_electrons must be a nonnegative even integer strictly less than atomic_number");
  }
  if (policy == F12FrozenCorePolicy::AllActive) {
    return {0, 0, 0};
  }
  std::array<int, 3> total{0, 0, 0};
  if (policy == F12FrozenCorePolicy::CoreValenceActive) {
    if (atomic_number <= 10) {
      total = {0, 0, 0};
    } else if (atomic_number <= 18) {
      total = {1, 0, 0};
    } else if (atomic_number <= 36) {
      total = {2, 3, 0};
    } else if (atomic_number <= 54) {
      total = {3, 6, 5};
    } else {
      throw std::invalid_argument("core_spd_counts_for_atom supports Z <= 54 (H through Xe)");
    }
  } else {
    if (atomic_number <= 2) {
      total = {0, 0, 0};
    } else if (atomic_number <= 13) {
      total = {1, 0, 0};
    } else if (atomic_number <= 18) {
      total = {2, 3, 0};
    } else if (atomic_number <= 30) {
      total = {3, 6, 0};
    } else if (atomic_number <= 36) {
      total = (policy == F12FrozenCorePolicy::ValenceFrozenCoreSpd) ? std::array<int, 3>{3, 6, 5}
                                                                    : std::array<int, 3>{3, 6, 0};
    } else if (atomic_number <= 48) {
      total = {4, 9, 5};
    } else if (atomic_number <= 54) {
      total = (policy == F12FrozenCorePolicy::ValenceFrozenCoreSpd) ? std::array<int, 3>{4, 9, 10}
                                                                    : std::array<int, 3>{4, 9, 5};
    } else {
      throw std::invalid_argument("core_spd_counts_for_atom supports Z <= 54 (H through Xe)");
    }
  }
  // Subtract closed-shell ECP core pairs by standard noble/subshell counts.
  std::array<int, 3> ecp{0, 0, 0};
  switch (ecp_core_electrons) {
    case 0:
      ecp = {0, 0, 0};
      break;
    case 2:
      ecp = {1, 0, 0};
      break;
    case 10:
      ecp = {2, 3, 0};
      break;
    case 18:
      ecp = {3, 6, 0};
      break;
    case 28:
      ecp = {3, 6, 5};
      break;
    case 36:
      ecp = {4, 9, 5};
      break;
    case 46:
      ecp = {4, 9, 10};
      break;
    default:
      throw std::invalid_argument(
          "shell-character frozen-core selection requires a standard closed-shell ECP core "
          "(0, 2, 10, 18, 28, 36, or 46 electrons)");
  }
  return {
      total[0] > ecp[0] ? static_cast<std::size_t>(total[0] - ecp[0]) : 0,
      total[1] > ecp[1] ? static_cast<std::size_t>(total[1] - ecp[1]) : 0,
      total[2] > ecp[2] ? static_cast<std::size_t>(total[2] - ecp[2]) : 0,
  };
}

// Resolve sorted frozen occupied indices for one spin channel from explicit indices, a policy,
// or a lowest-energy prefix count, enforcing the configured shell-gap guard (#3588 2.2a).
std::vector<std::size_t> resolve_correction_frozen_indices(
    const core::System& obs_system, std::span<const double> overlap, std::span<const double> c_mo,
    std::span<const double> eps, std::size_t n_occ,
    const std::vector<std::size_t>& explicit_indices, std::size_t n_frozen_count,
    const std::optional<F12FrozenCorePolicy>& policy_opt, bool use_shell_char, double min_gap_eh,
    const tensor::CpuLinalgPlan& plan, const char* spin_label) {
  if (!explicit_indices.empty()) {
    std::vector<std::size_t> sorted = explicit_indices;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t k = 0; k < sorted.size(); ++k) {
      if (sorted[k] >= n_occ) {
        throw std::invalid_argument("explicit frozen orbital index out of occupied range");
      }
      if (k > 0 && sorted[k] == sorted[k - 1]) {
        throw std::invalid_argument("duplicate explicit frozen orbital index");
      }
    }
    if (is_prefix_frozen_set(sorted) && min_gap_eh > 0.0) {
      (void)check_frozen_core_shell_gap_cpu(eps, sorted.size(), n_occ, min_gap_eh, true,
                                            spin_label);
    } else if (min_gap_eh > 0.0 && !sorted.empty()) {
      const auto active = build_active_from_frozen_occ(n_occ, sorted, true, "explicit frozen");
      for (std::size_t f : sorted) {
        for (std::size_t a : active) {
          const double gap = std::abs(eps[a] - eps[f]);
          if (!std::isfinite(gap) || gap < min_gap_eh) {
            throw std::invalid_argument(
                "explicit frozen-core orbital selection splits a near-degenerate shell (|dE|=" +
                std::to_string(gap) + " Eh < " + std::to_string(min_gap_eh) + " Eh)");
          }
        }
      }
    }
    return sorted;
  }
  if (policy_opt.has_value()) {
    if (use_shell_char) {
      return select_frozen_core_orbitals_cpu(obs_system, overlap, c_mo, eps, n_occ, *policy_opt,
                                             min_gap_eh, plan, spin_label, /*allow_empty=*/true)
          .frozen_indices;
    }
    n_frozen_count = f12_frozen_core_orbitals_for_system(obs_system, *policy_opt);
  }
  if (n_frozen_count > n_occ) {
    throw std::invalid_argument("n_frozen exceeds occupied orbital count");
  }
  if (n_frozen_count > 0 && min_gap_eh > 0.0) {
    (void)check_frozen_core_shell_gap_cpu(eps, n_frozen_count, n_occ, min_gap_eh, true, spin_label);
  }
  std::vector<std::size_t> prefix(n_frozen_count, 0);
  for (std::size_t i = 0; i < n_frozen_count; ++i) prefix[i] = i;
  return prefix;
}

void validate_cv_subset_of_valence(const std::vector<std::size_t>& frozen_cv,
                                   const std::vector<std::size_t>& frozen_val, const char* label) {
  for (std::size_t idx : frozen_cv) {
    if (!std::binary_search(frozen_val.begin(), frozen_val.end(), idx)) {
      throw std::invalid_argument(
          std::string(label) +
          ": ΔCV requires frozen CV orbitals to form a subset of the valence frozen core");
    }
  }
}

// Evaluate frozen-core closed-shell DF-MP2 correlation energy and exact analytic nuclear forces
// on a converged DF-RHF reference (supporting non-prefix frozen orbitals and separate JK/RIFIT
// auxiliary bases, #3588).
DfMp2StateResult evaluate_frozen_core_df_mp2_corr(
    const core::System& obs_system, const core::System& jk_aux_system,
    const core::System& corr_aux_system, const ConvergedDfRhfReference& ref,
    const integrals::DensityFittingIntegralData& df_jk,
    const integrals::DensityFittingIntegralData& df_corr,
    const integrals::DensityFittingMetricFactor& j_spec_corr, const std::vector<double>& b_mo_corr,
    bool separate_jk_corr, const std::vector<double>& overlap_deriv,
    const std::vector<double>& hcore_deriv, const std::vector<std::size_t>& frozen_occ,
    bool compute_forces, bool use_minres_cphf, const tensor::CpuLinalgPlan& plan) {
  const auto active_occ = build_active_from_frozen_occ(ref.n_occ, frozen_occ, false, "DF-MP2 RHF");
  const bool prefix_frozen = is_prefix_frozen_set(frozen_occ);
  const std::size_t n_frozen = frozen_occ.size();
  constexpr double kFrozenGapTolerance = 1.0e-8;
  for (std::size_t f : frozen_occ) {
    for (std::size_t oi : active_occ) {
      const double gap = ref.eps[oi] - ref.eps[f];
      if (!std::isfinite(gap) || std::abs(gap) <= kFrozenGapTolerance) {
        throw std::invalid_argument(
            "frozen-core boundary splits degenerate or near-degenerate occupied orbitals; "
            "freeze or activate the entire degenerate shell");
      }
    }
  }
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t n_occ = ref.n_occ;
  const std::size_t n_act = active_occ.size();
  const std::size_t n_vir = n_mo - n_occ;
  const std::size_t naux_jk = ref.naux;
  const std::size_t naux_corr = df_corr.naux;

  // Build active-occupied B_ov [naux_corr, n_act, n_vir] via our build-time AOT kernel
  // `ordinary_df_aot::run_ordinary_df_factors_cpu` when frozen_occ is a prefix and n_mo == nbf,
  // otherwise slicing b_mo_corr over active_occ.
  std::vector<double> b_ov(naux_corr * n_act * n_vir, 0.0);
  if (prefix_frozen && n_mo == nbf) {
    ScopedCorrLinalgPlan guard(plan);
    std::vector<double> ao_coulomb_aux_major(naux_corr * nbf_sq, 0.0);
    for (std::size_t ij = 0; ij < nbf_sq; ++ij) {
      for (std::size_t p = 0; p < naux_corr; ++p) {
        ao_coulomb_aux_major[p * nbf_sq + ij] = df_corr.three_center[ij * naux_corr + p];
      }
    }
    std::vector<double> zero_bar(naux_corr * n_act * n_vir, 0.0);
    const std::size_t arena_elems =
        mp2::ordinary_df_aot::ordinary_df_factors_arena_elements(nbf, n_frozen, n_occ, naux_corr);
    std::vector<double> arena(arena_elems, 0.0);
    mp2::ordinary_df_aot::ordinary_df_factors_Inputs inp{ao_coulomb_aux_major.data(),
                                                         ref.c_mo.data(), zero_bar.data(),
                                                         j_spec_corr.inverse_square_root.data()};
    const auto aot_out = mp2::ordinary_df_aot::run_ordinary_df_factors_cpu(
        nbf, n_frozen, n_occ, naux_corr, inp, arena.data(), arena.size(), dispatch_corr_gemm);
    std::copy(aot_out.B, aot_out.B + naux_corr * n_act * n_vir, b_ov.begin());
  } else {
    for (std::size_t p = 0; p < naux_corr; ++p) {
      const double* bp = b_mo_corr.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_act; ++i) {
        const std::size_t oi = active_occ[i];
        for (std::size_t a = 0; a < n_vir; ++a) {
          b_ov[(p * n_act + i) * n_vir + a] = bp[oi * n_mo + (n_occ + a)];
        }
      }
    }
  }

  // Build (ia|jb) [n_act, n_vir, n_act, n_vir] via single GEMM: B_ov^T * B_ov.
  const std::size_t av = n_act * n_vir;
  std::vector<double> iajb(av * av, 0.0);
  tensor::cpu_gemm('T', 'N', av, av, naux_corr, b_ov.data(), b_ov.data(), iajb.data(), 1.0, 0.0,
                   plan);

  std::vector<double> t2(av * av, 0.0);
  std::vector<double> t2_tilde(av * av, 0.0);
  double e_mp2 = 0.0;
  for (std::size_t i = 0; i < n_act; ++i) {
    const double ei = ref.eps[active_occ[i]];
    for (std::size_t j = 0; j < n_act; ++j) {
      const double ej = ref.eps[active_occ[j]];
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double ea = ref.eps[n_occ + a];
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double eb = ref.eps[n_occ + b];
          const double g_iajb = iajb[(i * n_vir + a) * av + (j * n_vir + b)];
          const double g_ibja = iajb[(i * n_vir + b) * av + (j * n_vir + a)];
          const double denom = ei + ej - ea - eb;
          const double t_ijab = g_iajb / denom;
          const double tt_ijab = (2.0 * g_iajb - g_ibja) / denom;
          t2[(i * n_vir + a) * av + (j * n_vir + b)] = t_ijab;
          t2_tilde[(i * n_vir + a) * av + (j * n_vir + b)] = tt_ijab;
          e_mp2 += tt_ijab * g_iajb;
        }
      }
    }
  }

  DfMp2StateResult res;
  res.corr_energy = e_mp2;
  if (!compute_forces) {
    return res;
  }

  // 1. Unrelaxed MP2 one-particle density P^(2) [n_mo, n_mo].
  std::vector<double> p2(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) {
    const std::size_t oi = active_occ[i];
    for (std::size_t j = 0; j < n_act; ++j) {
      const std::size_t oj = active_occ[j];
      double acc = 0.0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t kb = 0; kb < av; ++kb) {
          acc += t2_tilde[(i * n_vir + a) * av + kb] * t2[(j * n_vir + a) * av + kb];
        }
      }
      p2[oi * n_mo + oj] = -2.0 * acc;
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      double acc = 0.0;
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t jc = 0; jc < av; ++jc) {
          acc += t2_tilde[(i * n_vir + a) * av + jc] * t2[(i * n_vir + b) * av + jc];
        }
      }
      p2[(n_occ + a) * n_mo + (n_occ + b)] = 2.0 * acc;
    }
  }

  // 2. Non-separable 3-index amplitude density Gamma[P_corr, i_act, a] = 2 sum_{jb} t_tilde B_ov.
  std::vector<double> gamma_ov(naux_corr * av, 0.0);
  tensor::cpu_gemm('N', 'T', naux_corr, av, av, b_ov.data(), t2_tilde.data(), gamma_ov.data(), 2.0,
                   0.0, plan);

  // Build M[r, q] (orbital rotation gradient contributions from 2e MP2 correlation integrals):
  std::vector<double> m_mat(n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < naux_corr; ++p) {
    const double* bp = b_mo_corr.data() + p * n_mo * n_mo;
    const double* gp = gamma_ov.data() + p * av;
    for (std::size_t r = 0; r < n_mo; ++r) {
      for (std::size_t i = 0; i < n_act; ++i) {
        double acc = 0.0;
        for (std::size_t a = 0; a < n_vir; ++a) {
          acc += gp[i * n_vir + a] * bp[r * n_mo + (n_occ + a)];
        }
        m_mat[r * n_mo + active_occ[i]] += acc;
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        double acc = 0.0;
        for (std::size_t i = 0; i < n_act; ++i) {
          acc += gp[i * n_vir + a] * bp[r * n_mo + active_occ[i]];
        }
        m_mat[r * n_mo + (n_occ + a)] += acc;
      }
    }
  }

  // 3. Frozen-core / active-occupied off-diagonal relaxation (valid for arbitrary frozen sets):
  //    P^(2)_{f, oi} = P^(2)_{oi, f} = M[f, oi] / (eps[oi] - eps[f]).
  for (std::size_t f : frozen_occ) {
    for (std::size_t oi : active_occ) {
      const double denom = ref.eps[oi] - ref.eps[f];
      if (!std::isfinite(denom) || std::abs(denom) <= kFrozenGapTolerance) {
        throw std::invalid_argument(
            "frozen-core boundary splits degenerate or near-degenerate occupied orbitals; "
            "freeze or activate the entire degenerate shell");
      }
      const double val = m_mat[f * n_mo + oi] / denom;
      p2[f * n_mo + oi] = val;
      p2[oi * n_mo + f] = val;
    }
  }

  // 4. Solve closed-shell RHF CPHF Z-vector using the JK auxiliary basis (`ref.b_mo`):
  auto build_fock_response_mo = [&](const std::vector<double>& d_mo) {
    std::vector<double> g_mo(n_mo * n_mo, 0.0);
    std::vector<double> tmp1(n_mo * n_mo, 0.0), tmp2(n_mo * n_mo, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double* bp = ref.b_mo.data() + p * n_mo * n_mo;
      double q_val = 0.0;
      for (std::size_t k = 0; k < n_mo * n_mo; ++k) q_val += bp[k] * d_mo[k];
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp, d_mo.data(), tmp1.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp1.data(), bp, tmp2.data(), 1.0, 0.0, plan);
      for (std::size_t k = 0; k < n_mo * n_mo; ++k) {
        g_mo[k] += 2.0 * q_val * bp[k] - tmp2[k];
      }
    }
    return g_mo;
  };

  const auto g_p2_unrelaxed = build_fock_response_mo(p2);
  const std::size_t n_ov = n_occ * n_vir;
  std::vector<double> rhs_z(n_ov, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      const std::size_t oa = n_occ + a;
      const double lag_grad =
          2.0 * (m_mat[oa * n_mo + i] - m_mat[i * n_mo + oa]) + 2.0 * g_p2_unrelaxed[oa * n_mo + i];
      rhs_z[i * n_vir + a] = -lag_grad;
    }
  }

  std::vector<double> diag_precond(n_ov, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double gap = ref.eps[n_occ + a] - ref.eps[i];
      if (!std::isfinite(gap) || std::abs(gap) <= 1.0e-12) {
        throw std::runtime_error("singular HOMO-LUMO gap in DF-MP2 CPHF Z-vector solve");
      }
      diag_precond[i * n_vir + a] = gap;
    }
  }

  std::vector<double> b_oo(naux_jk * n_occ * n_occ, 0.0);
  std::vector<double> b_ov_full(naux_jk * n_occ * n_vir, 0.0);
  std::vector<double> b_vv(naux_jk * n_vir * n_vir, 0.0);
  for (std::size_t p = 0; p < naux_jk; ++p) {
    const double* bp = ref.b_mo.data() + p * n_mo * n_mo;
    double* oo_p = b_oo.data() + p * n_occ * n_occ;
    double* ov_p = b_ov_full.data() + p * n_occ * n_vir;
    double* vv_p = b_vv.data() + p * n_vir * n_vir;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) oo_p[i * n_occ + j] = bp[i * n_mo + j];
      for (std::size_t a = 0; a < n_vir; ++a) ov_p[i * n_vir + a] = bp[i * n_mo + (n_occ + a)];
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        vv_p[a * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
      }
    }
  }

  std::vector<double> tmp_ov(n_ov, 0.0);
  std::vector<double> tmp_oo(n_occ * n_occ, 0.0);
  response::LinearResponseProblem cphf_problem{
      n_ov,
      [&](std::span<const double> x, std::span<double> y) {
        if (x.size() != n_ov || y.size() != n_ov) {
          throw std::invalid_argument("DF-MP2 CPHF response vector has the wrong shape");
        }
        for (std::size_t idx = 0; idx < n_ov; ++idx) {
          y[idx] = diag_precond[idx] * x[idx];
        }
        for (std::size_t p = 0; p < naux_jk; ++p) {
          const double* oo_p = b_oo.data() + p * n_occ * n_occ;
          const double* ov_p = b_ov_full.data() + p * n_occ * n_vir;
          const double* vv_p = b_vv.data() + p * n_vir * n_vir;
          double q = 0.0;
          for (std::size_t idx = 0; idx < n_ov; ++idx) {
            q += ov_p[idx] * x[idx];
          }
          const double four_q = 4.0 * q;
          for (std::size_t idx = 0; idx < n_ov; ++idx) {
            y[idx] += four_q * ov_p[idx];
          }
          tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, oo_p, x.data(), tmp_ov.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', n_occ, n_vir, n_vir, tmp_ov.data(), vv_p, y.data(), -1.0, 1.0,
                           plan);
          tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, ov_p, x.data(), tmp_oo.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, tmp_oo.data(), ov_p, y.data(), -1.0, 1.0,
                           plan);
        }
      },
      response::LinearResponseSymmetry::Symmetric};

  std::vector<double> z_solution(n_ov, 0.0);
  {
    const auto cphf_res =
        detail::solve_symmetric_cphf_host(cphf_problem, diag_precond, rhs_z, 0, use_minres_cphf);
    if (!cphf_res.converged) {
      throw std::runtime_error(
          std::string("RHF CPHF Z-vector solve did not converge in DF-MP2 gradient: ") +
          response::gmres_status_name(cphf_res.gmres_status));
    }
    z_solution.assign(cphf_res.solution.begin(), cphf_res.solution.end());
  }
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      // Z_{ia} multiplies dF^{skel}_{ia} once; symmetric P^(2)_{ia} = P^(2)_{ai} = 0.5 * Z_{ia}.
      const double val = 0.5 * z_solution[i * n_vir + a];
      p2[i * n_mo + (n_occ + a)] = val;
      p2[(n_occ + a) * n_mo + i] = val;
    }
  }

  // 5. Energy-weighted MP2 density W^(2) in MO basis (multiplies -dS_MO):
  //    Using symmetric orthogonalization K_sym = -1/2 dS_MO:
  //    - occ-occ: W_{ij} = M_{ij} + M_{ji} + 1/2 (eps_i + eps_j) P^(2)_{ij} + G(P^(2))_{ij}
  //    - vir-vir: W_{ab} = M_{ab} + M_{ba} + 1/2 (eps_a + eps_b) P^(2)_{ab}
  //    - occ-vir: W_{ia} = W_{ai} = M_{ia} + eps_i P^(2)_{ia}  (Wait: check! Under K_sym = -1/2 dS,
  //      dE_MP2/dS_{ia} comes from: (a) -M_{ia} - M_{ai} from 2e integrals, plus (b) from Z-vector
  //      where dF_{ai} = ... - eps_i dS_{ia} - eps_a dS_{ia}? Wait:
  //      In canonical basis, C^T S C = I => K_{ia} + K_{ai} = -dS_{ia}.
  //      Eliminating K_{ia} = -K_{ai} - dS_{ia} gives:
  //      dL = dE_skel + sum_{p<=q} (-1/2 dS_{pq}) * ...
  //      Explicitly: write K = K_asym + K_sym with K_sym = -1/2 dS, K_asym^T = -K_asym!
  //      For any symmetric S-dependent term:
  //      - Integral term: 2 sum_{q, i_act} K_{qi} M_{qi} + 2 sum_{q, a_vir} K_{qa} M_{qa}
  //        Setting K_{pq} = -1/2 dS_{pq} contributes -sum_{pq} (M_{pq} + M_{qp}) * 0.5? No:
  //        2 * (-1/2 dS_{pq}) M_{pq} = -sum_{pq} M_{pq} dS_{pq} = -sum_{p,q} 1/2(M_{pq}+M_{qp})
  //        dS_{pq}!
  //      - Fock term Tr(P^(2) dF):
  //        dF_{pq} = dF^AO_{pq} + sum_r (K_{rp} F_{rq} + K_{rq} F_{pr}) + dF(dD_HF)_{pq}
  //        where dD_HF = C_o (K_{oo} + K_{oo}^T) C_o^T + ... = -C_o dS_{oo} C_o^T + (K_asym terms)!
  //        So K_sym = -1/2 dS contributes to Tr(P^(2) dF):
  //        1) -sum_{pq} P^(2)_{pq} * 1/2 (eps_p + eps_q) dS_{pq}
  //        2) from dD_HF = -C_o dS_{oo} C_o^T: -sum_{ij in occ} dS_{ij} * G(P^(2))_{ij}
  //           (Wait: G_mo = sum_{rs} P^(2)_{rs} [2(ij|rs) - (ir|js)]! Because F(D) = 2 J(D) - K(D),
  //           delta F(dD_HF) = [2 J(-dS_oo) - K(-dS_oo)], so Tr(P^(2) delta F) = -sum_{ij}
  //           G(P^(2))_{ij} dS_{ij}!)
  //      - THEREFORE W^(2)_{pq} = 1/2 (M_{pq} + M_{qp}) + 1/2 (eps_p + eps_q) P^(2)_{pq}
  //                              + [G(P^(2))_{pq} if p<n_occ && q<n_occ else 0]!
  //      Wait: what about K_asym_{ai} eliminated via CPHF? Notice K_asym was solved for dF_ai = 0
  //      where dF_ai ALREADY included K_sym = -1/2 dS_{ai} (eps_a + eps_i) and -G(dS_oo)_{ai},
  //      which is ALREADY accounted for by Tr(P^(2) dF) when P^(2)_{ai} = P^(2)_{ia} = 1/2 Z_{ai}!!
  //      LOOK HOW SYMMETRIC AND EXACT THAT FORMULA IS!
  const auto g_p2_relaxed = build_fock_response_mo(p2);
  std::vector<double> w2_mo(n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_mo; ++p) {
    for (std::size_t q = 0; q < n_mo; ++q) {
      double val = 0.5 * (m_mat[p * n_mo + q] + m_mat[q * n_mo + p]) +
                   0.5 * (ref.eps[p] + ref.eps[q]) * p2[p * n_mo + q];
      if (p < n_occ && q < n_occ) {
        val += g_p2_relaxed[p * n_mo + q];
      } else if ((p < n_occ) != (q < n_occ)) {
        val += 0.5 * g_p2_relaxed[p * n_mo + q];
      }
      w2_mo[p * n_mo + q] = val;
    }
  }

  // Transform P^(2) and W^(2) to AO basis: X_ao = C * X_mo * C^T.
  auto mo_to_ao = [&](const std::vector<double>& x_mo) {
    std::vector<double> tmp(nbf * n_mo, 0.0), x_ao(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ref.c_mo.data(), x_mo.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, tmp.data(), ref.c_mo.data(), x_ao.data(), 1.0, 0.0,
                     plan);
    return x_ao;
  };
  const auto p2_ao = mo_to_ao(p2);
  const auto w2_ao = mo_to_ao(w2_mo);

  const std::size_t ncoord = obs_system.atoms.size() * 3;
  std::vector<double> grad(ncoord, 0.0);
  for (std::size_t c = 0; c < ncoord; ++c) {
    const double* dh = hcore_deriv.data() + c * nbf_sq;
    const double* ds = overlap_deriv.data() + c * nbf_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      acc += p2_ao[k] * dh[k] - w2_ao[k] * ds[k];
    }
    grad[c] += acc;
  }

  // 6. Total DF B-derivative weights:
  //    (a) Separable response Tr(P^(2) dF^{AO}(D_HF)) on JK auxiliary basis (`jk_aux_system`)
  //    (b) Non-separable MP2 response on correlation auxiliary basis (`corr_aux_system`)
  std::vector<double> q_d(naux_jk, 0.0), q_p2(naux_jk, 0.0);
  tensor::cpu_gemv('N', naux_jk, nbf_sq, ref.b_ao.data(), ref.d_hf.data(), q_d.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('N', naux_jk, nbf_sq, ref.b_ao.data(), p2_ao.data(), q_p2.data(), 1.0, 0.0,
                   plan);

  std::vector<double> c_act(nbf * n_act, 0.0), c_vir(nbf * n_vir, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_act; ++i)
      c_act[mu * n_act + i] = ref.c_mo[mu * n_mo + active_occ[i]];
    for (std::size_t a = 0; a < n_vir; ++a) c_vir[mu * n_vir + a] = ref.c_mo[mu * n_mo + n_occ + a];
  }

  std::vector<double> db(nbf_sq, 0.0), dbp(nbf_sq, 0.0), tmp_ga(nbf * n_vir, 0.0),
      nonsep(nbf_sq, 0.0);
  if (!separate_jk_corr) {
    std::vector<double> y_mp2(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_hf.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), p2_ao.data(), dbp.data(), 1.0, 0.0,
                       plan);

      const double* gp = gamma_ov.data() + p * av;
      tensor::cpu_gemm('N', 'N', nbf, n_vir, n_act, c_act.data(), gp, tmp_ga.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, tmp_ga.data(), c_vir.data(), nonsep.data(), 1.0,
                       0.0, plan);

      double* yp = y_mp2.data() + p * nbf_sq;
      const double c1 = 2.0 * q_d[p];
      const double c2 = 2.0 * q_p2[p];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_ao[k] + c2 * ref.d_hf[k] - (dbp[k] + dbp[kt]) + (nonsep[k] + nonsep[kt]);
        }
      }
    }
    accumulate_df_b_derivative(obs_system, jk_aux_system, y_mp2, df_jk.three_center, df_jk.metric,
                               ref.j_spec, ref.metric_relative_threshold, nbf, grad, plan);
  } else {
    std::vector<double> y_sep(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_hf.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), p2_ao.data(), dbp.data(), 1.0, 0.0,
                       plan);
      double* yp = y_sep.data() + p * nbf_sq;
      const double c1 = 2.0 * q_d[p];
      const double c2 = 2.0 * q_p2[p];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_ao[k] + c2 * ref.d_hf[k] - (dbp[k] + dbp[kt]);
        }
      }
    }
    accumulate_df_b_derivative(obs_system, jk_aux_system, y_sep, df_jk.three_center, df_jk.metric,
                               ref.j_spec, ref.metric_relative_threshold, nbf, grad, plan);

    std::vector<double> y_nonsep(naux_corr * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_corr; ++p) {
      const double* gp = gamma_ov.data() + p * av;
      tensor::cpu_gemm('N', 'N', nbf, n_vir, n_act, c_act.data(), gp, tmp_ga.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_vir, tmp_ga.data(), c_vir.data(), nonsep.data(), 1.0,
                       0.0, plan);
      double* yp = y_nonsep.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = nonsep[k] + nonsep[kt];
        }
      }
    }
    accumulate_df_b_derivative(obs_system, corr_aux_system, y_nonsep, df_corr.three_center,
                               df_corr.metric, j_spec_corr, ref.metric_relative_threshold, nbf,
                               grad, plan);
  }

  res.corr_forces.resize(ncoord);
  for (std::size_t c = 0; c < ncoord; ++c) {
    res.corr_forces[c] = -grad[c];
  }
  return res;
}

struct ConvergedDfUhfReference {
  double hf_energy{0.0};
  std::size_t nbf{0};
  std::size_t n_mo{0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t naux{0};
  std::size_t scf_iterations{0};
  std::vector<double> c_alpha;     // [nbf, n_mo]
  std::vector<double> c_beta;      // [nbf, n_mo]
  std::vector<double> eps_alpha;   // [n_mo]
  std::vector<double> eps_beta;    // [n_mo]
  std::vector<double> d_alpha;     // [nbf, nbf]
  std::vector<double> d_beta;      // [nbf, nbf]
  std::vector<double> b_ao;        // [naux, nbf * nbf]
  std::vector<double> b_mo_alpha;  // [naux, n_mo * n_mo]
  std::vector<double> b_mo_beta;   // [naux, n_mo * n_mo]
  integrals::DensityFittingMetricFactor j_spec;
  double metric_relative_threshold{1.0e-10};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::vector<double> hf_forces;  // [ncoord], -dE_HF/dR
};

ConvergedDfUhfReference solve_open_shell_df_uhf_with_hcore(
    const core::System& obs_system, const core::System& df_aux_system,
    const integrals::DensityFittingIntegralData& df, std::size_t nbf, double nuclear_repulsion,
    const std::vector<double>& nuclear_repulsion_deriv, const std::vector<double>& overlap,
    const std::vector<double>& overlap_deriv, const std::vector<double>& hcore,
    const std::vector<double>& hcore_deriv, const F12CorrectionOptions& options) {
  if (obs_system.multiplicity < 1) {
    throw std::invalid_argument("open-shell DF-UMP2 ΔCV/ΔSR driver requires multiplicity >= 1");
  }
  if (!std::isfinite(options.metric_relative_threshold) ||
      options.metric_relative_threshold < 0.0 || options.metric_relative_threshold >= 1.0) {
    throw std::invalid_argument("metric_relative_threshold must be finite and in [0, 1)");
  }
  int ionic_sum = 0;
  for (const auto& atom : obs_system.atoms) {
    ionic_sum += atom.ionic_charge();
  }
  const int n_elec =
      obs_system.electron_count > 0 ? obs_system.electron_count : (ionic_sum - obs_system.charge);
  const int n_unpaired = obs_system.multiplicity - 1;
  if (n_elec <= 0 || n_unpaired < 0 || n_unpaired > n_elec || ((n_elec - n_unpaired) % 2) != 0) {
    throw std::invalid_argument("inconsistent electron count and spin multiplicity for DF-UHF");
  }
  const std::size_t n_occ_a = static_cast<std::size_t>((n_elec + n_unpaired) / 2);
  const std::size_t n_occ_b = static_cast<std::size_t>((n_elec - n_unpaired) / 2);
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  const auto& plan = options.linalg_plan;

  ConvergedDfUhfReference ref;
  ref.nbf = nbf;
  ref.n_occ_alpha = n_occ_a;
  ref.n_occ_beta = n_occ_b;
  ref.naux = naux;
  ref.metric_relative_threshold = options.metric_relative_threshold;
  ref.j_spec = build_metric_spectral(df.metric, naux, options.metric_relative_threshold,
                                     options.compute_forces, plan);

  const auto sym_inv_sqrt = symmetric_overlap_inv_sqrt_local(overlap, nbf, 1.0e-10, plan);
  const auto s_eig = tensor::cpu_symmetric_eigen(overlap, nbf, plan);
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] > 1.0e-10) kept.push_back(k);
  }
  const std::size_t n_mo = kept.size();
  if (n_mo <= n_occ_a) {
    throw std::invalid_argument("insufficient virtual orbitals in DF-UHF reference");
  }
  if (options.compute_forces && n_mo < nbf) {
    throw std::runtime_error(
        "DF-UHF analytic forces with discarded overlap modes are unsupported "
        "(retained-space rotation contribution would be omitted)");
  }
  ref.n_mo = n_mo;
  std::vector<double> ortho(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  ref.b_ao.assign(naux * nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, ref.j_spec.inverse_square_root.data(),
                   df.three_center.data(), ref.b_ao.data(), 1.0, 0.0, plan);

  auto diag_fock = [&](const std::vector<double>& f, std::vector<double>& c,
                       std::vector<double>& eps) {
    std::vector<double> tmp(nbf * n_mo, 0.0), fo(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, f.data(), ortho.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), fo.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < n_mo; ++i) {
      for (std::size_t j = i + 1; j < n_mo; ++j) {
        const double sym = 0.5 * (fo[i * n_mo + j] + fo[j * n_mo + i]);
        fo[i * n_mo + j] = sym;
        fo[j * n_mo + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(fo), n_mo, plan);
    eps = eig.values;
    c.assign(nbf * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c.data(), 1.0,
                     0.0, plan);
  };

  auto build_d = [&](const std::vector<double>& c, std::size_t n_occ_s, std::vector<double>& c_occ,
                     std::vector<double>& d) {
    c_occ.assign(nbf * n_occ_s, 0.0);
    d.assign(nbf_sq, 0.0);
    if (n_occ_s == 0) return;
    for (std::size_t mu = 0; mu < nbf; ++mu)
      for (std::size_t i = 0; i < n_occ_s; ++i) c_occ[mu * n_occ_s + i] = c[mu * n_mo + i];
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
  };

  std::vector<double> c_a, c_b, eps_a, eps_b, c_occ_a, c_occ_b, d_a, d_b;
  if (!options.initial_density_alpha.empty() && !options.initial_density_beta.empty()) {
    if (options.initial_density_alpha.size() != nbf_sq ||
        options.initial_density_beta.size() != nbf_sq) {
      throw std::invalid_argument("F12 correction UHF warm-start density size mismatch");
    }
    std::vector<double> dt0(nbf_sq, 0.0), aux0(naux, 0.0), j0(nbf_sq, 0.0);
    std::vector<double> ka0(nbf_sq, 0.0), kb0(nbf_sq, 0.0), tmp0(nbf_sq, 0.0);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      dt0[k] = options.initial_density_alpha[k] + options.initial_density_beta[k];
    }
    tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), dt0.data(), aux0.data(), 1.0, 0.0, plan);
    tensor::cpu_gemv('T', naux, nbf_sq, ref.b_ao.data(), aux0.data(), j0.data(), 1.0, 0.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, options.initial_density_alpha.data(),
                       tmp0.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp0.data(), bp, ka0.data(), 1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, options.initial_density_beta.data(),
                       tmp0.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp0.data(), bp, kb0.data(), 1.0, 1.0, plan);
    }
    std::vector<double> fa0(nbf_sq, 0.0), fb0(nbf_sq, 0.0);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fa0[k] = hcore[k] + j0[k] - ka0[k];
      fb0[k] = hcore[k] + j0[k] - kb0[k];
    }
    diag_fock(fa0, c_a, eps_a);
    diag_fock(fb0, c_b, eps_b);
    build_d(c_a, n_occ_a, c_occ_a, d_a);
    build_d(c_b, n_occ_b, c_occ_b, d_b);
  } else {
    diag_fock(hcore, c_a, eps_a);
    c_b = c_a;
    eps_b = eps_a;
    build_d(c_a, n_occ_a, c_occ_a, d_a);
    build_d(c_b, n_occ_b, c_occ_b, d_b);
  }

  constexpr std::size_t kMaxDiis = 8;
  constexpr std::size_t kMaxStabilityRestarts = 6;
  std::vector<double> d_tot(nbf_sq, 0.0), aux_vec(naux, 0.0), j_mat(nbf_sq, 0.0);
  std::vector<double> ka_mat(nbf_sq, 0.0), kb_mat(nbf_sq, 0.0);
  std::vector<double> half_ka(nbf * std::max<std::size_t>(n_occ_a, 1), 0.0);
  std::vector<double> half_kb(nbf * std::max<std::size_t>(n_occ_b, 1), 0.0);
  std::vector<double> fa(nbf_sq, 0.0), fb(nbf_sq, 0.0);
  std::vector<double> half_mo(nbf * n_mo, 0.0);
  ref.b_mo_alpha.assign(naux * n_mo * n_mo, 0.0);
  ref.b_mo_beta.assign(naux * n_mo * n_mo, 0.0);

  auto build_comm_vec = [&](const std::vector<double>& f, const std::vector<double>& d) {
    std::vector<double> fd(nbf_sq, 0.0), fds(nbf_sq, 0.0), cm(nbf_sq, 0.0), t1(nbf_sq, 0.0),
        err(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, f.data(), d.data(), fd.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fd.data(), overlap.data(), fds.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < nbf; ++i)
      for (std::size_t j = 0; j < nbf; ++j) cm[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, cm.data(), sym_inv_sqrt.data(), t1.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, sym_inv_sqrt.data(), t1.data(), err.data(), 1.0, 0.0,
                     plan);
    return err;
  };

  for (std::size_t stab_attempt = 0;; ++stab_attempt) {
    std::vector<std::vector<double>> diis_fa, diis_fb, diis_e;
    double prev_e = std::numeric_limits<double>::quiet_NaN();
    bool converged = false;

    for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
      for (std::size_t k = 0; k < nbf_sq; ++k) d_tot[k] = d_a[k] + d_b[k];
      tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), d_tot.data(), aux_vec.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemv('T', naux, nbf_sq, ref.b_ao.data(), aux_vec.data(), j_mat.data(), 1.0, 0.0,
                       plan);
      std::fill(ka_mat.begin(), ka_mat.end(), 0.0);
      std::fill(kb_mat.begin(), kb_mat.end(), 0.0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bp = ref.b_ao.data() + p * nbf_sq;
        if (n_occ_a > 0) {
          tensor::cpu_gemm('N', 'N', nbf, n_occ_a, nbf, bp, c_occ_a.data(), half_ka.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_a, half_ka.data(), half_ka.data(),
                           ka_mat.data(), 1.0, 1.0, plan);
        }
        if (n_occ_b > 0) {
          tensor::cpu_gemm('N', 'N', nbf, n_occ_b, nbf, bp, c_occ_b.data(), half_kb.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_b, half_kb.data(), half_kb.data(),
                           kb_mat.data(), 1.0, 1.0, plan);
        }
      }
      double elec = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        fa[k] = hcore[k] + j_mat[k] - ka_mat[k];
        fb[k] = hcore[k] + j_mat[k] - kb_mat[k];
        elec += 0.5 * (d_a[k] * (hcore[k] + fa[k]) + d_b[k] * (hcore[k] + fb[k]));
      }
      const double energy = nuclear_repulsion + elec;
      const double comm_a =
          orthonormal_commutator_norm_local(fa, d_a, overlap, sym_inv_sqrt, nbf, plan);
      const double comm_b =
          orthonormal_commutator_norm_local(fb, d_b, overlap, sym_inv_sqrt, nbf, plan);
      const double comm = std::max(comm_a, comm_b);
      const double de = std::isfinite(prev_e) ? std::abs(energy - prev_e) : 1.0;
      prev_e = energy;

      if (iter > 1 && de < options.scf_energy_tolerance &&
          comm < options.scf_commutator_tolerance) {
        std::vector<double> ca_c, cb_c, ea_c, eb_c, coa_c, cob_c, da_c, db_c;
        diag_fock(fa, ca_c, ea_c);
        diag_fock(fb, cb_c, eb_c);
        build_d(ca_c, n_occ_a, coa_c, da_c);
        build_d(cb_c, n_occ_b, cob_c, db_c);
        double max_d_diff = 0.0;
        for (std::size_t k = 0; k < nbf_sq; ++k) {
          max_d_diff = std::max(max_d_diff, std::abs(da_c[k] - d_a[k]));
          max_d_diff = std::max(max_d_diff, std::abs(db_c[k] - d_b[k]));
        }
        const double aufbau_tol = std::max(1.0e-9, 10.0 * options.scf_commutator_tolerance);
        if (std::isfinite(max_d_diff) && max_d_diff <= aufbau_tol) {
          c_a = std::move(ca_c);
          c_b = std::move(cb_c);
          eps_a = std::move(ea_c);
          eps_b = std::move(eb_c);
          d_a = std::move(da_c);
          d_b = std::move(db_c);
          ref.hf_energy = energy;
          ref.scf_iterations += iter;
          converged = true;
          break;
        }
      }

      auto ea_vec = build_comm_vec(fa, d_a);
      auto eb_vec = build_comm_vec(fb, d_b);
      std::vector<double> joint_e(2 * nbf_sq, 0.0);
      std::copy(ea_vec.begin(), ea_vec.end(), joint_e.begin());
      std::copy(eb_vec.begin(), eb_vec.end(),
                joint_e.begin() + static_cast<std::ptrdiff_t>(nbf_sq));
      if (diis_fa.size() == kMaxDiis) {
        diis_fa.erase(diis_fa.begin());
        diis_fb.erase(diis_fb.begin());
        diis_e.erase(diis_e.begin());
      }
      diis_fa.push_back(fa);
      diis_fb.push_back(fb);
      diis_e.push_back(std::move(joint_e));

      std::vector<double> fa_use = fa, fb_use = fb;
      if (diis_fa.size() >= 2) {
        const std::size_t m = diis_fa.size();
        const std::size_t dim = m + 1;
        std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = i; j < m; ++j) {
            const double dot = vec_dot(diis_e[i], diis_e[j]);
            bmat[i * dim + j] = dot;
            bmat[j * dim + i] = dot;
          }
          max_diag = std::max(max_diag, std::abs(bmat[i * dim + i]));
        }
        const double inv_scale = (max_diag > 1.0e-30) ? (1.0 / max_diag) : 1.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
          bmat[i * dim + m] = -1.0;
          bmat[m * dim + i] = -1.0;
        }
        rhs[m] = -1.0;
        if (solve_linear_system(bmat, rhs, dim)) {
          std::fill(fa_use.begin(), fa_use.end(), 0.0);
          std::fill(fb_use.begin(), fb_use.end(), 0.0);
          for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t k = 0; k < nbf_sq; ++k) {
              fa_use[k] += rhs[i] * diis_fa[i][k];
              fb_use[k] += rhs[i] * diis_fb[i][k];
            }
          }
        }
      }
      diag_fock(fa_use, c_a, eps_a);
      diag_fock(fb_use, c_b, eps_b);
      build_d(c_a, n_occ_a, c_occ_a, d_a);
      build_d(c_b, n_occ_b, c_occ_b, d_b);
    }
    if (!converged) {
      throw std::runtime_error("open-shell DF-UHF failed to converge in F12 correction driver");
    }

    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_a.data(), half_mo.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_a.data(), half_mo.data(),
                       ref.b_mo_alpha.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_b.data(), half_mo.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_b.data(), half_mo.data(),
                       ref.b_mo_beta.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
    }

    if (!options.enforce_internal_stability) {
      break;
    }
    scf::UhfStabilityOptions stab_opts = options.stability_options;
    stab_opts.linalg_plan = plan;
    const auto stab = scf::check_df_uhf_internal_stability(
        naux, n_mo, n_occ_a, n_occ_b, eps_a, eps_b, ref.b_mo_alpha, ref.b_mo_beta, stab_opts);
    ref.internal_stability = stab;
    ref.stability_restarts = stab_attempt;
    if (stab.status != scf::OrbitalStabilityStatus::Unstable ||
        stab_attempt >= kMaxStabilityRestarts || stab.lowest_eigenvector.empty()) {
      break;
    }
    auto eval_uhf_energy = [&](const std::vector<double>& ca_try,
                               const std::vector<double>& cb_try) {
      std::vector<double> coa_t, cob_t, da_t, db_t;
      build_d(ca_try, n_occ_a, coa_t, da_t);
      build_d(cb_try, n_occ_b, cob_t, db_t);
      std::vector<double> dt(nbf_sq, 0.0), av(naux, 0.0), jm(nbf_sq, 0.0), kam(nbf_sq, 0.0),
          kbm(nbf_sq, 0.0);
      for (std::size_t k = 0; k < nbf_sq; ++k) dt[k] = da_t[k] + db_t[k];
      tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), dt.data(), av.data(), 1.0, 0.0, plan);
      tensor::cpu_gemv('T', naux, nbf_sq, ref.b_ao.data(), av.data(), jm.data(), 1.0, 0.0, plan);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* bp = ref.b_ao.data() + p * nbf_sq;
        if (n_occ_a > 0) {
          tensor::cpu_gemm('N', 'N', nbf, n_occ_a, nbf, bp, coa_t.data(), half_ka.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_a, half_ka.data(), half_ka.data(), kam.data(),
                           1.0, 1.0, plan);
        }
        if (n_occ_b > 0) {
          tensor::cpu_gemm('N', 'N', nbf, n_occ_b, nbf, bp, cob_t.data(), half_kb.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_b, half_kb.data(), half_kb.data(), kbm.data(),
                           1.0, 1.0, plan);
        }
      }
      double el = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        el += 0.5 * (da_t[k] * (2.0 * hcore[k] + jm[k] - kam[k]) +
                     db_t[k] * (2.0 * hcore[k] + jm[k] - kbm[k]));
      }
      return nuclear_repulsion + el;
    };
    const std::size_t n_vir_a = n_mo - n_occ_a;
    const std::size_t n_vir_b = n_mo - n_occ_b;
    const std::size_t dim_a = n_occ_a * n_vir_a;
    const std::size_t dim_b = n_occ_b * n_vir_b;
    bool stepped_down = false;
    for (double step : {0.35, 0.15, 0.05}) {
      auto ca_rot = c_a;
      auto cb_rot = c_b;
      if (dim_a > 0 && stab.lowest_eigenvector.size() >= dim_a) {
        ca_rot = scf::rotate_mo_coefficients_orthogonal(
            c_a, nbf, n_mo, n_occ_a, std::span<const double>(stab.lowest_eigenvector.data(), dim_a),
            step, plan);
      }
      if (dim_b > 0 && stab.lowest_eigenvector.size() >= dim_a + dim_b) {
        cb_rot = scf::rotate_mo_coefficients_orthogonal(
            c_b, nbf, n_mo, n_occ_b,
            std::span<const double>(stab.lowest_eigenvector.data() + dim_a, dim_b), step, plan);
      }
      if (eval_uhf_energy(ca_rot, cb_rot) < ref.hf_energy - 1.0e-12) {
        c_a = std::move(ca_rot);
        c_b = std::move(cb_rot);
        build_d(c_a, n_occ_a, c_occ_a, d_a);
        build_d(c_b, n_occ_b, c_occ_b, d_b);
        stepped_down = true;
        break;
      }
    }
    if (!stepped_down) {
      break;
    }
  }

  ref.c_alpha = std::move(c_a);
  ref.c_beta = std::move(c_b);
  ref.eps_alpha = std::move(eps_a);
  ref.eps_beta = std::move(eps_b);
  ref.d_alpha = std::move(d_a);
  ref.d_beta = std::move(d_b);

  if (options.compute_forces) {
    const std::size_t ncoord = obs_system.atoms.size() * 3;
    std::vector<double> grad(nuclear_repulsion_deriv.begin(), nuclear_repulsion_deriv.end());

    std::vector<double> w_tot(nbf_sq, 0.0);
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      const double ei = ref.eps_alpha[i];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double cm = ei * ref.c_alpha[mu * n_mo + i];
        for (std::size_t nu = 0; nu < nbf; ++nu)
          w_tot[mu * nbf + nu] += cm * ref.c_alpha[nu * n_mo + i];
      }
    }
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      const double ei = ref.eps_beta[i];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double cm = ei * ref.c_beta[mu * n_mo + i];
        for (std::size_t nu = 0; nu < nbf; ++nu)
          w_tot[mu * nbf + nu] += cm * ref.c_beta[nu * n_mo + i];
      }
    }
    for (std::size_t k = 0; k < nbf_sq; ++k) d_tot[k] = ref.d_alpha[k] + ref.d_beta[k];
    for (std::size_t c = 0; c < ncoord; ++c) {
      const double* dh = hcore_deriv.data() + c * nbf_sq;
      const double* ds = overlap_deriv.data() + c * nbf_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < nbf_sq; ++k) acc += d_tot[k] * dh[k] - w_tot[k] * ds[k];
      grad[c] += acc;
    }

    // Two-electron DF-UHF gradient wrt B_P:
    // Y_hf[P] = (B_P · D_tot) D_tot - (D_a B_P D_a) - (D_b B_P D_b).
    std::vector<double> q_p(naux, 0.0);
    tensor::cpu_gemv('N', naux, nbf_sq, ref.b_ao.data(), d_tot.data(), q_p.data(), 1.0, 0.0, plan);
    std::vector<double> y_hf(naux * nbf_sq, 0.0);
    std::vector<double> db(nbf_sq, 0.0), dbd_a(nbf_sq, 0.0), dbd_b(nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_alpha.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), ref.d_alpha.data(), dbd_a.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_beta.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), ref.d_beta.data(), dbd_b.data(), 1.0,
                       0.0, plan);
      double* yp = y_hf.data() + p * nbf_sq;
      const double qp = q_p[p];
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        yp[k] = qp * d_tot[k] - dbd_a[k] - dbd_b[k];
      }
    }
    accumulate_df_b_derivative(obs_system, df_aux_system, y_hf, df.three_center, df.metric,
                               ref.j_spec, ref.metric_relative_threshold, nbf, grad, plan);

    ref.hf_forces.resize(ncoord);
    for (std::size_t c = 0; c < ncoord; ++c) ref.hf_forces[c] = -grad[c];
  }
  return ref;
}

// Evaluate frozen-core open-shell DF-UMP2 correlation energy and exact analytic nuclear forces
// on a converged DF-UHF reference (supporting non-prefix frozen orbitals and separate JK/RIFIT
// auxiliary bases, #3588).
DfMp2StateResult evaluate_frozen_core_df_ump2_corr(
    const core::System& obs_system, const core::System& jk_aux_system,
    const core::System& corr_aux_system, const ConvergedDfUhfReference& ref,
    const integrals::DensityFittingIntegralData& df_jk,
    const integrals::DensityFittingIntegralData& df_corr,
    const integrals::DensityFittingMetricFactor& j_spec_corr,
    const std::vector<double>& b_mo_corr_alpha, const std::vector<double>& b_mo_corr_beta,
    bool separate_jk_corr, const std::vector<double>& overlap_deriv,
    const std::vector<double>& hcore_deriv, const std::vector<std::size_t>& frozen_occ_a,
    const std::vector<std::size_t>& frozen_occ_b, bool compute_forces,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t oa = ref.n_occ_alpha;
  const std::size_t ob = ref.n_occ_beta;
  const auto active_a =
      build_active_from_frozen_occ(oa, frozen_occ_a, ob > frozen_occ_b.size(), "DF-UMP2 alpha");
  const auto active_b =
      build_active_from_frozen_occ(ob, frozen_occ_b, !active_a.empty(), "DF-UMP2 beta");
  constexpr double kFrozenGapTolerance = 1.0e-8;
  for (std::size_t f : frozen_occ_a) {
    for (std::size_t oi : active_a) {
      const double gap_a = ref.eps_alpha[oi] - ref.eps_alpha[f];
      if (!std::isfinite(gap_a) || std::abs(gap_a) <= kFrozenGapTolerance) {
        throw std::invalid_argument(
            "frozen-core boundary splits degenerate alpha occupied orbitals in DF-UMP2");
      }
    }
  }
  for (std::size_t f : frozen_occ_b) {
    for (std::size_t oi : active_b) {
      const double gap_b = ref.eps_beta[oi] - ref.eps_beta[f];
      if (!std::isfinite(gap_b) || std::abs(gap_b) <= kFrozenGapTolerance) {
        throw std::invalid_argument(
            "frozen-core boundary splits degenerate beta occupied orbitals in DF-UMP2");
      }
    }
  }
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t act_a = active_a.size();
  const std::size_t act_b = active_b.size();
  const std::size_t va = n_mo - oa;
  const std::size_t vb = n_mo - ob;
  const std::size_t naux_jk = ref.naux;
  const std::size_t naux_corr = df_corr.naux;

  std::vector<double> ba_ov(naux_corr * act_a * va, 0.0);
  std::vector<double> bb_ov(naux_corr * act_b * vb, 0.0);
  for (std::size_t p = 0; p < naux_corr; ++p) {
    const double* pa = b_mo_corr_alpha.data() + p * n_mo * n_mo;
    const double* pb = b_mo_corr_beta.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < act_a; ++i)
      for (std::size_t a = 0; a < va; ++a)
        ba_ov[(p * act_a + i) * va + a] = pa[active_a[i] * n_mo + (oa + a)];
    for (std::size_t i = 0; i < act_b; ++i)
      for (std::size_t a = 0; a < vb; ++a)
        bb_ov[(p * act_b + i) * vb + a] = pb[active_b[i] * n_mo + (ob + a)];
  }

  const std::size_t av_a = act_a * va;
  const std::size_t av_b = act_b * vb;
  std::vector<double> eo_a(act_a, 0.0), ev_a(va, 0.0), eo_b(act_b, 0.0), ev_b(vb, 0.0);
  for (std::size_t i = 0; i < act_a; ++i) eo_a[i] = ref.eps_alpha[active_a[i]];
  for (std::size_t a = 0; a < va; ++a) ev_a[a] = ref.eps_alpha[oa + a];
  for (std::size_t i = 0; i < act_b; ++i) eo_b[i] = ref.eps_beta[active_b[i]];
  for (std::size_t a = 0; a < vb; ++a) ev_b[a] = ref.eps_beta[ob + a];

  // Evaluate spin-resolved DF-UMP2 energy, unrelaxed densities P^{(2)}_{oo/vv}, and
  // non-separable 3-index gamma via build-time compiler AOT kernels
  // (`mp2/unrestricted_df_response.py`: TensorIR primal + transpose_program AD).
  namespace ss_aot = generativeqc::mp2::df_ump2_same_aot;
  namespace ab_aot = generativeqc::mp2::df_ump2_opp_aot;
  ScopedCorrLinalgPlan guard(plan);
  const double bar_force_neg_one = -1.0;

  double e_mp2 = 0.0;
  std::vector<double> p2_a, p2_b, gamma_a, gamma_b;
  if (compute_forces) {
    p2_a.assign(n_mo * n_mo, 0.0);
    p2_b.assign(n_mo * n_mo, 0.0);
    gamma_a.assign(naux_corr * av_a, 0.0);
    gamma_b.assign(naux_corr * av_b, 0.0);
  }

  if (act_a > 0 && va > 0 && naux_corr > 0) {
    std::vector<double> arena(
        ss_aot::df_ump2_same_spin_weights_arena_elements(naux_corr, act_a, va), 0.0);
    ss_aot::df_ump2_same_spin_weights_Inputs inp{};
    inp.B_alpha = ba_ov.data();
    inp.bar_force = &bar_force_neg_one;
    inp.eo_alpha = eo_a.data();
    inp.ev_alpha = ev_a.data();
    const auto out = ss_aot::run_df_ump2_same_spin_weights_cpu(
        naux_corr, act_a, va, inp, arena.data(), arena.size(), dispatch_corr_gemm);
    e_mp2 += *out.energy;
    if (compute_forces) {
      for (std::size_t i = 0; i < act_a; ++i)
        for (std::size_t j = 0; j < act_a; ++j)
          p2_a[active_a[i] * n_mo + active_a[j]] += out.bar_Fo_alpha[i * act_a + j];
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b)
          p2_a[(oa + a) * n_mo + (oa + b)] += out.bar_Fv_alpha[a * va + b];
      for (std::size_t k = 0; k < naux_corr * av_a; ++k) gamma_a[k] += 0.5 * out.bar_B_alpha[k];
    }
  }
  if (act_b > 0 && vb > 0 && naux_corr > 0) {
    std::vector<double> arena(
        ss_aot::df_ump2_same_spin_weights_arena_elements(naux_corr, act_b, vb), 0.0);
    ss_aot::df_ump2_same_spin_weights_Inputs inp{};
    inp.B_alpha = bb_ov.data();
    inp.bar_force = &bar_force_neg_one;
    inp.eo_alpha = eo_b.data();
    inp.ev_alpha = ev_b.data();
    const auto out = ss_aot::run_df_ump2_same_spin_weights_cpu(
        naux_corr, act_b, vb, inp, arena.data(), arena.size(), dispatch_corr_gemm);
    e_mp2 += *out.energy;
    if (compute_forces) {
      for (std::size_t i = 0; i < act_b; ++i)
        for (std::size_t j = 0; j < act_b; ++j)
          p2_b[active_b[i] * n_mo + active_b[j]] += out.bar_Fo_alpha[i * act_b + j];
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          p2_b[(ob + a) * n_mo + (ob + b)] += out.bar_Fv_alpha[a * vb + b];
      for (std::size_t k = 0; k < naux_corr * av_b; ++k) gamma_b[k] += 0.5 * out.bar_B_alpha[k];
    }
  }
  if (act_a > 0 && va > 0 && act_b > 0 && vb > 0 && naux_corr > 0) {
    std::vector<double> arena(
        ab_aot::df_ump2_opp_spin_weights_arena_elements(naux_corr, act_a, va, act_b, vb), 0.0);
    ab_aot::df_ump2_opp_spin_weights_Inputs inp{};
    inp.B_alpha = ba_ov.data();
    inp.B_beta = bb_ov.data();
    inp.bar_force = &bar_force_neg_one;
    inp.eo_alpha = eo_a.data();
    inp.eo_beta = eo_b.data();
    inp.ev_alpha = ev_a.data();
    inp.ev_beta = ev_b.data();
    const auto out = ab_aot::run_df_ump2_opp_spin_weights_cpu(
        naux_corr, act_a, va, act_b, vb, inp, arena.data(), arena.size(), dispatch_corr_gemm);
    e_mp2 += *out.energy;
    if (compute_forces) {
      for (std::size_t i = 0; i < act_a; ++i)
        for (std::size_t j = 0; j < act_a; ++j)
          p2_a[active_a[i] * n_mo + active_a[j]] += out.bar_Fo_alpha[i * act_a + j];
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b)
          p2_a[(oa + a) * n_mo + (oa + b)] += out.bar_Fv_alpha[a * va + b];
      for (std::size_t i = 0; i < act_b; ++i)
        for (std::size_t j = 0; j < act_b; ++j)
          p2_b[active_b[i] * n_mo + active_b[j]] += out.bar_Fo_beta[i * act_b + j];
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          p2_b[(ob + a) * n_mo + (ob + b)] += out.bar_Fv_beta[a * vb + b];
      for (std::size_t k = 0; k < naux_corr * av_a; ++k) gamma_a[k] += 0.5 * out.bar_B_alpha[k];
      for (std::size_t k = 0; k < naux_corr * av_b; ++k) gamma_b[k] += 0.5 * out.bar_B_beta[k];
    }
  }

  DfMp2StateResult res;
  res.corr_energy = e_mp2;
  if (!compute_forces) {
    return res;
  }

  // Orbital rotation gradient contributions m_a, m_b [n_mo, n_mo] from correlation DF integrals.
  auto build_m_spin = [&](const std::vector<double>& b_mo, const std::vector<double>& gamma,
                          std::size_t o_s, const std::vector<std::size_t>& act_idx,
                          std::size_t v_s) {
    std::vector<double> m(n_mo * n_mo, 0.0);
    const std::size_t act_s = act_idx.size();
    const std::size_t av_s = act_s * v_s;
    if (av_s == 0) return m;
    for (std::size_t p = 0; p < naux_corr; ++p) {
      const double* bp = b_mo.data() + p * n_mo * n_mo;
      const double* gp = gamma.data() + p * av_s;
      for (std::size_t r = 0; r < n_mo; ++r) {
        for (std::size_t i = 0; i < act_s; ++i) {
          double acc = 0.0;
          for (std::size_t a = 0; a < v_s; ++a) acc += gp[i * v_s + a] * bp[r * n_mo + (o_s + a)];
          m[r * n_mo + act_idx[i]] += acc;
        }
        for (std::size_t a = 0; a < v_s; ++a) {
          double acc = 0.0;
          for (std::size_t i = 0; i < act_s; ++i)
            acc += gp[i * v_s + a] * bp[r * n_mo + act_idx[i]];
          m[r * n_mo + (o_s + a)] += acc;
        }
      }
    }
    return m;
  };
  const auto m_a = build_m_spin(b_mo_corr_alpha, gamma_a, oa, active_a, va);
  const auto m_b = build_m_spin(b_mo_corr_beta, gamma_b, ob, active_b, vb);

  // 3. Frozen-core / active-occupied off-diagonal relaxation for both spins.
  for (std::size_t f : frozen_occ_a) {
    for (std::size_t oi : active_a) {
      const double denom = ref.eps_alpha[oi] - ref.eps_alpha[f];
      const double val = m_a[f * n_mo + oi] / denom;
      p2_a[f * n_mo + oi] = val;
      p2_a[oi * n_mo + f] = val;
    }
  }
  for (std::size_t f : frozen_occ_b) {
    for (std::size_t oi : active_b) {
      const double denom = ref.eps_beta[oi] - ref.eps_beta[f];
      const double val = m_b[f * n_mo + oi] / denom;
      p2_b[f * n_mo + oi] = val;
      p2_b[oi * n_mo + f] = val;
    }
  }

  // 4. Coupled DF-UHF CPHF Z-vector solve on the JK auxiliary basis (`ref.b_mo_alpha/beta`).
  auto build_uhf_fock_resp = [&](const std::vector<double>& xa, const std::vector<double>& xb) {
    const std::size_t n_mo_sq = n_mo * n_mo;
    std::vector<double> ga(n_mo_sq, 0.0), gb(n_mo_sq, 0.0);
    std::vector<double> t1(n_mo_sq, 0.0), t2(n_mo_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double* bpa = ref.b_mo_alpha.data() + p * n_mo_sq;
      const double* bpb = ref.b_mo_beta.data() + p * n_mo_sq;
      double q = 0.0;
      for (std::size_t k = 0; k < n_mo_sq; ++k) q += bpa[k] * xa[k] + bpb[k] * xb[k];
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bpa, xa.data(), t1.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, t1.data(), bpa, t2.data(), 1.0, 0.0, plan);
      for (std::size_t k = 0; k < n_mo_sq; ++k) ga[k] += q * bpa[k] - t2[k];
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bpb, xb.data(), t1.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, t1.data(), bpb, t2.data(), 1.0, 0.0, plan);
      for (std::size_t k = 0; k < n_mo_sq; ++k) gb[k] += q * bpb[k] - t2[k];
    }
    return std::make_pair(std::move(ga), std::move(gb));
  };

  const auto [ga_unrel, gb_unrel] = build_uhf_fock_resp(p2_a, p2_b);
  const std::size_t ov_a = oa * va;
  const std::size_t ov_b = ob * vb;
  const std::size_t ov_tot = ov_a + ov_b;
  std::vector<double> rhs_z(ov_tot, 0.0), diag_precond(ov_tot, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t a = 0; a < va; ++a) {
      const std::size_t pa = oa + a;
      rhs_z[i * va + a] =
          -2.0 * (m_a[pa * n_mo + i] - m_a[i * n_mo + pa]) - 2.0 * ga_unrel[pa * n_mo + i];
      diag_precond[i * va + a] = std::max(std::abs(ref.eps_alpha[pa] - ref.eps_alpha[i]), 1.0e-2);
    }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t a = 0; a < vb; ++a) {
      const std::size_t pa = ob + a;
      rhs_z[ov_a + i * vb + a] =
          -2.0 * (m_b[pa * n_mo + i] - m_b[i * n_mo + pa]) - 2.0 * gb_unrel[pa * n_mo + i];
      diag_precond[ov_a + i * vb + a] =
          std::max(std::abs(ref.eps_beta[pa] - ref.eps_beta[i]), 1.0e-2);
    }

  if (ov_tot > 0) {
    std::vector<double> sym_a(n_mo * n_mo, 0.0), sym_b(n_mo * n_mo, 0.0);
    response::LinearResponseProblem cphf_problem{
        ov_tot, [&](std::span<const double> x, std::span<double> y) {
          std::fill(sym_a.begin(), sym_a.end(), 0.0);
          std::fill(sym_b.begin(), sym_b.end(), 0.0);
          for (std::size_t i = 0; i < oa; ++i)
            for (std::size_t a = 0; a < va; ++a) {
              const double v = x[i * va + a];
              sym_a[(oa + a) * n_mo + i] = v;
              sym_a[i * n_mo + (oa + a)] = v;
            }
          for (std::size_t i = 0; i < ob; ++i)
            for (std::size_t a = 0; a < vb; ++a) {
              const double v = x[ov_a + i * vb + a];
              sym_b[(ob + a) * n_mo + i] = v;
              sym_b[i * n_mo + (ob + a)] = v;
            }
          const auto [ga, gb] = build_uhf_fock_resp(sym_a, sym_b);
          for (std::size_t i = 0; i < oa; ++i)
            for (std::size_t a = 0; a < va; ++a) {
              const std::size_t pa = oa + a;
              y[i * va + a] =
                  (ref.eps_alpha[pa] - ref.eps_alpha[i]) * x[i * va + a] + ga[pa * n_mo + i];
            }
          for (std::size_t i = 0; i < ob; ++i)
            for (std::size_t a = 0; a < vb; ++a) {
              const std::size_t pa = ob + a;
              y[ov_a + i * vb + a] =
                  (ref.eps_beta[pa] - ref.eps_beta[i]) * x[ov_a + i * vb + a] + gb[pa * n_mo + i];
            }
        }};
    const auto cphf_res =
        detail::solve_symmetric_cphf_host(cphf_problem, diag_precond, rhs_z, 0, true);
    if (!cphf_res.converged) {
      throw std::runtime_error(
          std::string("UHF CPHF Z-vector solve did not converge in DF-UMP2 gradient: ") +
          response::gmres_status_name(cphf_res.gmres_status));
    }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t a = 0; a < va; ++a) {
        const double val = 0.5 * cphf_res.solution[i * va + a];
        p2_a[i * n_mo + (oa + a)] = val;
        p2_a[(oa + a) * n_mo + i] = val;
      }
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t a = 0; a < vb; ++a) {
        const double val = 0.5 * cphf_res.solution[ov_a + i * vb + a];
        p2_b[i * n_mo + (ob + a)] = val;
        p2_b[(ob + a) * n_mo + i] = val;
      }
  }

  // 5. Spin-resolved energy-weighted densities w2_a, w2_b in MO -> AO.
  const auto [ga_rel, gb_rel] = build_uhf_fock_resp(p2_a, p2_b);
  auto build_w2_spin = [&](const std::vector<double>& m, const std::vector<double>& eps,
                           const std::vector<double>& p2, const std::vector<double>& g_rel,
                           std::size_t o_s) {
    std::vector<double> w2(n_mo * n_mo, 0.0);
    for (std::size_t p = 0; p < n_mo; ++p)
      for (std::size_t q = 0; q < n_mo; ++q) {
        double val =
            0.5 * (m[p * n_mo + q] + m[q * n_mo + p]) + 0.5 * (eps[p] + eps[q]) * p2[p * n_mo + q];
        if (p < o_s && q < o_s) {
          val += g_rel[p * n_mo + q];
        } else if ((p < o_s) != (q < o_s)) {
          val += 0.5 * g_rel[p * n_mo + q];
        }
        w2[p * n_mo + q] = val;
      }
    return w2;
  };
  const auto w2_a = build_w2_spin(m_a, ref.eps_alpha, p2_a, ga_rel, oa);
  const auto w2_b = build_w2_spin(m_b, ref.eps_beta, p2_b, gb_rel, ob);

  auto mo_to_ao = [&](const std::vector<double>& c, const std::vector<double>& x_mo) {
    std::vector<double> tmp(nbf * n_mo, 0.0), x_ao(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, c.data(), x_mo.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, tmp.data(), c.data(), x_ao.data(), 1.0, 0.0, plan);
    return x_ao;
  };
  const auto p2_a_ao = mo_to_ao(ref.c_alpha, p2_a);
  const auto p2_b_ao = mo_to_ao(ref.c_beta, p2_b);
  const auto w2_a_ao = mo_to_ao(ref.c_alpha, w2_a);
  const auto w2_b_ao = mo_to_ao(ref.c_beta, w2_b);

  std::vector<double> p2_tot(nbf_sq, 0.0), d_tot(nbf_sq, 0.0), w2_tot(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf_sq; ++k) {
    p2_tot[k] = p2_a_ao[k] + p2_b_ao[k];
    d_tot[k] = ref.d_alpha[k] + ref.d_beta[k];
    w2_tot[k] = w2_a_ao[k] + w2_b_ao[k];
  }

  const std::size_t ncoord = obs_system.atoms.size() * 3;
  std::vector<double> grad(ncoord, 0.0);
  for (std::size_t c = 0; c < ncoord; ++c) {
    const double* dh = hcore_deriv.data() + c * nbf_sq;
    const double* ds = overlap_deriv.data() + c * nbf_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) acc += p2_tot[k] * dh[k] - w2_tot[k] * ds[k];
    grad[c] += acc;
  }

  // 6. Total DF B-derivative weights (separable on JKFit, non-separable on correlation RIFIT).
  std::vector<double> q_d(naux_jk, 0.0), q_p2(naux_jk, 0.0);
  tensor::cpu_gemv('N', naux_jk, nbf_sq, ref.b_ao.data(), d_tot.data(), q_d.data(), 1.0, 0.0, plan);
  tensor::cpu_gemv('N', naux_jk, nbf_sq, ref.b_ao.data(), p2_tot.data(), q_p2.data(), 1.0, 0.0,
                   plan);

  std::vector<double> ca_act(nbf * act_a, 0.0), ca_vir(nbf * va, 0.0);
  std::vector<double> cb_act(nbf * act_b, 0.0), cb_vir(nbf * vb, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < act_a; ++i)
      ca_act[mu * act_a + i] = ref.c_alpha[mu * n_mo + active_a[i]];
    for (std::size_t a = 0; a < va; ++a) ca_vir[mu * va + a] = ref.c_alpha[mu * n_mo + oa + a];
    for (std::size_t i = 0; i < act_b; ++i)
      cb_act[mu * act_b + i] = ref.c_beta[mu * n_mo + active_b[i]];
    for (std::size_t a = 0; a < vb; ++a) cb_vir[mu * vb + a] = ref.c_beta[mu * n_mo + ob + a];
  }

  std::vector<double> db(nbf_sq, 0.0), dbpa(nbf_sq, 0.0), dbpb(nbf_sq, 0.0);
  std::vector<double> tmp_ga(nbf * std::max<std::size_t>(va, 1), 0.0);
  std::vector<double> tmp_gb(nbf * std::max<std::size_t>(vb, 1), 0.0);
  std::vector<double> nonsep_a(nbf_sq, 0.0), nonsep_b(nbf_sq, 0.0);
  if (!separate_jk_corr) {
    std::vector<double> y_mp2(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_alpha.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), p2_a_ao.data(), dbpa.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_beta.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), p2_b_ao.data(), dbpb.data(), 1.0, 0.0,
                       plan);

      std::fill(nonsep_a.begin(), nonsep_a.end(), 0.0);
      if (act_a > 0 && va > 0) {
        tensor::cpu_gemm('N', 'N', nbf, va, act_a, ca_act.data(), gamma_a.data() + p * av_a,
                         tmp_ga.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, va, tmp_ga.data(), ca_vir.data(), nonsep_a.data(), 1.0,
                         0.0, plan);
      }
      std::fill(nonsep_b.begin(), nonsep_b.end(), 0.0);
      if (act_b > 0 && vb > 0) {
        tensor::cpu_gemm('N', 'N', nbf, vb, act_b, cb_act.data(), gamma_b.data() + p * av_b,
                         tmp_gb.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, vb, tmp_gb.data(), cb_vir.data(), nonsep_b.data(), 1.0,
                         0.0, plan);
      }

      double* yp = y_mp2.data() + p * nbf_sq;
      const double c1 = q_d[p];
      const double c2 = q_p2[p];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_tot[k] + c2 * d_tot[k] - (dbpa[k] + dbpa[kt]) - (dbpb[k] + dbpb[kt]) +
                  (nonsep_a[k] + nonsep_a[kt]) + (nonsep_b[k] + nonsep_b[kt]);
        }
      }
    }
    accumulate_df_b_derivative(obs_system, jk_aux_system, y_mp2, df_jk.three_center, df_jk.metric,
                               ref.j_spec, ref.metric_relative_threshold, nbf, grad, plan);
  } else {
    std::vector<double> y_sep(naux_jk * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_jk; ++p) {
      const double* bp = ref.b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_alpha.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), p2_a_ao.data(), dbpa.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, ref.d_beta.data(), bp, db.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, db.data(), p2_b_ao.data(), dbpb.data(), 1.0, 0.0,
                       plan);
      double* yp = y_sep.data() + p * nbf_sq;
      const double c1 = q_d[p];
      const double c2 = q_p2[p];
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = c1 * p2_tot[k] + c2 * d_tot[k] - (dbpa[k] + dbpa[kt]) - (dbpb[k] + dbpb[kt]);
        }
      }
    }
    accumulate_df_b_derivative(obs_system, jk_aux_system, y_sep, df_jk.three_center, df_jk.metric,
                               ref.j_spec, ref.metric_relative_threshold, nbf, grad, plan);

    std::vector<double> y_nonsep(naux_corr * nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux_corr; ++p) {
      std::fill(nonsep_a.begin(), nonsep_a.end(), 0.0);
      if (act_a > 0 && va > 0) {
        tensor::cpu_gemm('N', 'N', nbf, va, act_a, ca_act.data(), gamma_a.data() + p * av_a,
                         tmp_ga.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, va, tmp_ga.data(), ca_vir.data(), nonsep_a.data(), 1.0,
                         0.0, plan);
      }
      std::fill(nonsep_b.begin(), nonsep_b.end(), 0.0);
      if (act_b > 0 && vb > 0) {
        tensor::cpu_gemm('N', 'N', nbf, vb, act_b, cb_act.data(), gamma_b.data() + p * av_b,
                         tmp_gb.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, vb, tmp_gb.data(), cb_vir.data(), nonsep_b.data(), 1.0,
                         0.0, plan);
      }
      double* yp = y_nonsep.data() + p * nbf_sq;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const std::size_t k = mu * nbf + nu;
          const std::size_t kt = nu * nbf + mu;
          yp[k] = (nonsep_a[k] + nonsep_a[kt]) + (nonsep_b[k] + nonsep_b[kt]);
        }
      }
    }
    accumulate_df_b_derivative(obs_system, corr_aux_system, y_nonsep, df_corr.three_center,
                               df_corr.metric, j_spec_corr, ref.metric_relative_threshold, nbf,
                               grad, plan);
  }

  res.corr_forces.resize(ncoord);
  for (std::size_t c = 0; c < ncoord; ++c) res.corr_forces[c] = -grad[c];
  return res;
}

// Build MO-transformed correlation DF tensor B_mo_corr [naux_corr, n_mo, n_mo] for a given
// MO coefficient matrix when a separate JKFit auxiliary basis is supplied.
std::vector<double> build_corr_b_mo_cpu(const integrals::DensityFittingIntegralData& df_corr,
                                        const integrals::DensityFittingMetricFactor& j_spec_corr,
                                        const std::vector<double>& c_mo, std::size_t nbf,
                                        std::size_t n_mo, const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux_corr = df_corr.naux;
  const std::size_t nbf_sq = nbf * nbf;
  std::vector<double> b_ao_corr(naux_corr * nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', naux_corr, nbf_sq, naux_corr, j_spec_corr.inverse_square_root.data(),
                   df_corr.three_center.data(), b_ao_corr.data(), 1.0, 0.0, plan);
  std::vector<double> b_mo_corr(naux_corr * n_mo * n_mo, 0.0);
  std::vector<double> half(nbf * n_mo, 0.0);
  for (std::size_t p = 0; p < naux_corr; ++p) {
    const double* bp = b_ao_corr.data() + p * nbf_sq;
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_mo.data(), half.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_mo.data(), half.data(),
                     b_mo_corr.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
  }
  return b_mo_corr;
}

}  // namespace

std::size_t f12_frozen_core_orbitals_for_atom(int atomic_number, int ecp_core_electrons,
                                              F12FrozenCorePolicy policy) {
  if (atomic_number < 1) {
    throw std::invalid_argument("atomic_number must be positive");
  }
  if (ecp_core_electrons < 0 || (ecp_core_electrons % 2) != 0 ||
      ecp_core_electrons >= atomic_number) {
    throw std::invalid_argument(
        "ecp_core_electrons must be a nonnegative even integer strictly less than atomic_number");
  }
  if (policy == F12FrozenCorePolicy::AllActive) {
    return 0;
  }
  const int ecp_pairs = ecp_core_electrons / 2;
  int total_core = 0;
  if (policy == F12FrozenCorePolicy::CoreValenceActive) {
    // Deep core only: H..Ne -> 0; Na..Ar -> 1s (1); K..Kr -> 1s2s2p (5); Rb..Xe -> 1s..3d (14).
    if (atomic_number <= 10) {
      total_core = 0;
    } else if (atomic_number <= 18) {
      total_core = 1;
    } else if (atomic_number <= 36) {
      total_core = 5;
    } else if (atomic_number <= 54) {
      total_core = 14;
    } else {
      throw std::invalid_argument(
          "f12_frozen_core_orbitals_for_atom supports Z <= 54 (H through Xe)");
    }
  } else {
    // ValenceFrozenCore / ValenceFrozenCoreSpd (#3529):
    // Unify Na, Mg, Al (Z <= 13) to freeze 1s only (correlating shallow 2s2p semi-core
    // in the main valence space so ΔCV vanishes identically on Na/Mg/Al).
    if (atomic_number <= 2) {
      total_core = 0;
    } else if (atomic_number <= 13) {
      total_core = 1;
    } else if (atomic_number <= 18) {
      total_core = 5;
    } else if (atomic_number <= 30) {
      total_core = 9;
    } else if (atomic_number <= 36) {
      total_core = (policy == F12FrozenCorePolicy::ValenceFrozenCoreSpd) ? 14 : 9;
    } else if (atomic_number <= 48) {
      total_core = 18;
    } else if (atomic_number <= 54) {
      total_core = (policy == F12FrozenCorePolicy::ValenceFrozenCoreSpd) ? 23 : 18;
    } else {
      throw std::invalid_argument(
          "f12_frozen_core_orbitals_for_atom supports Z <= 54 (H through Xe)");
    }
  }
  return total_core > ecp_pairs ? static_cast<std::size_t>(total_core - ecp_pairs) : 0;
}

std::size_t f12_frozen_core_orbitals_for_system(const core::System& system,
                                                F12FrozenCorePolicy policy) {
  std::size_t total = 0;
  for (const auto& atom : system.atoms) {
    total += f12_frozen_core_orbitals_for_atom(atom.atomic_number, atom.ecp_core, policy);
  }
  return total;
}

FrozenCoreShellGapResult check_frozen_core_shell_gap_cpu(std::span<const double> orbital_energies,
                                                         std::size_t n_frozen, std::size_t n_occ,
                                                         double min_gap_eh, bool strict,
                                                         const char* spin_label) {
  if (!std::isfinite(min_gap_eh) || min_gap_eh < 0.0) {
    throw std::invalid_argument("min_gap_eh must be finite and nonnegative");
  }
  if (n_occ > orbital_energies.size()) {
    throw std::invalid_argument("n_occ exceeds orbital_energies length for shell-gap check");
  }
  FrozenCoreShellGapResult out;
  if (n_frozen == 0 || min_gap_eh == 0.0 || n_frozen >= n_occ) {
    out.passed = true;
    return out;
  }
  const double e_hi_frozen = orbital_energies[n_frozen - 1];
  const double e_lo_active = orbital_energies[n_frozen];
  if (!std::isfinite(e_hi_frozen) || !std::isfinite(e_lo_active)) {
    throw std::invalid_argument("non-finite orbital energies across frozen-core boundary");
  }
  const double gap = e_lo_active - e_hi_frozen;
  out.boundary_gap_eh = gap;
  out.nearest_below = 0;
  for (std::size_t k = n_frozen - 1; k > 0; --k) {
    if (orbital_energies[k] - orbital_energies[k - 1] >= min_gap_eh) {
      out.nearest_below = k;
      break;
    }
  }
  for (std::size_t k = n_frozen + 1; k < n_occ; ++k) {
    if (orbital_energies[k] - orbital_energies[k - 1] >= min_gap_eh) {
      out.nearest_above = k;
      break;
    }
  }
  out.passed = (gap >= min_gap_eh);
  if (!out.passed && strict) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << "Frozen-core boundary n_frozen=" << n_frozen;
    if (spin_label != nullptr && spin_label[0] != '\0') {
      oss << " (" << spin_label << " spin)";
    }
    oss << " splits a near-degenerate shell: eps[" << n_frozen << "] - eps[" << (n_frozen - 1)
        << "] = " << e_lo_active << " - (" << e_hi_frozen << ") = " << gap << " Eh < "
        << std::setprecision(4) << min_gap_eh << " Eh. Nearest admissible frozen count";
    if (out.nearest_above.has_value()) {
      oss << "s: " << out.nearest_below << " and " << *out.nearest_above << ".";
    } else {
      oss << ": " << out.nearest_below << ".";
    }
    throw std::invalid_argument(oss.str());
  }
  return out;
}

FrozenCoreShellSelectionResult select_frozen_core_orbitals_cpu(
    const core::System& obs_system, std::span<const double> overlap,
    std::span<const double> mo_coefficients, std::span<const double> orbital_energies,
    std::size_t n_occ, F12FrozenCorePolicy policy, double min_gap_eh,
    const tensor::CpuLinalgPlan& plan, const char* spin_label, bool allow_empty) {
  if (!std::isfinite(min_gap_eh) || min_gap_eh < 0.0) {
    throw std::invalid_argument("min_gap_eh must be finite and nonnegative");
  }
  const std::size_t nbf = molecule::ao_count(obs_system);
  if (nbf == 0 || overlap.size() != nbf * nbf) {
    throw std::invalid_argument("shell-character frozen-core selection overlap size mismatch");
  }
  if (mo_coefficients.size() % nbf != 0) {
    throw std::invalid_argument("shell-character frozen-core selection MO size mismatch");
  }
  const std::size_t n_mo = mo_coefficients.size() / nbf;
  if (n_occ > n_mo || n_occ > orbital_energies.size()) {
    throw std::invalid_argument("shell-character frozen-core selection n_occ exceeds MO count");
  }
  FrozenCoreShellSelectionResult res;
  const std::size_t total_expected = f12_frozen_core_orbitals_for_system(obs_system, policy);
  if (total_expected == 0 || n_occ == 0) {
    res.active_indices.resize(n_occ);
    for (std::size_t i = 0; i < n_occ; ++i) res.active_indices[i] = i;
    res.is_prefix = true;
    return res;
  }
  if (total_expected > n_occ || (!allow_empty && total_expected == n_occ)) {
    throw std::invalid_argument(
        "shell-character frozen-core policy leaves zero active occupied orbitals");
  }
  if (total_expected == n_occ) {
    res.frozen_indices.resize(n_occ);
    for (std::size_t i = 0; i < n_occ; ++i) res.frozen_indices[i] = i;
    res.is_prefix = true;
    return res;
  }

  // Group atoms by unique (atomic_number, ecp_core) species so symmetry-delocalized core
  // orbitals across equivalent atoms (e.g. N2 1s_g/1s_u) retain full weight in their bucket.
  using SpeciesKey = std::pair<int, int>;
  std::map<SpeciesKey, std::size_t> species_to_group;
  std::vector<SpeciesKey> groups;
  std::vector<std::array<std::size_t, 3>> needed_per_group;
  for (const auto& atom : obs_system.atoms) {
    const SpeciesKey key{atom.atomic_number, atom.ecp_core};
    auto [it, inserted] = species_to_group.emplace(key, groups.size());
    if (inserted) {
      groups.push_back(key);
      needed_per_group.push_back({0, 0, 0});
    }
    const auto atom_spd = core_spd_counts_for_atom(atom.atomic_number, atom.ecp_core, policy);
    for (std::size_t l = 0; l < 3; ++l) {
      needed_per_group[it->second][l] += atom_spd[l];
    }
  }

  // Map every AO basis function mu to its (species_group, angular_momentum) bucket.
  std::vector<std::pair<std::size_t, std::uint32_t>> ao_bucket(nbf, {0, 0});
  std::size_t ao_offset = 0;
  for (const auto& shell : obs_system.shells) {
    if (shell.atom_index >= obs_system.atoms.size()) {
      throw std::invalid_argument("shell atom_index out of range in frozen-core selection");
    }
    const auto& atom = obs_system.atoms[shell.atom_index];
    const std::size_t g = species_to_group.at(SpeciesKey{atom.atomic_number, atom.ecp_core});
    const std::size_t n_ao_shell =
        molecule::shell_ao_count(shell.angular_momentum, obs_system.basis_representation);
    for (std::size_t k = 0; k < n_ao_shell; ++k) {
      ao_bucket[ao_offset + k] = {g, shell.angular_momentum};
    }
    ao_offset += n_ao_shell;
  }
  if (ao_offset != nbf) {
    throw std::runtime_error("shell AO offset mismatch in frozen-core selection");
  }

  // Compute symmetric S^{1/2} and Löwdin-orthogonalized occupied MOs C_low = S^{1/2} C_occ.
  std::vector<double> s_sym(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      s_sym[i * nbf + j] = 0.5 * (overlap[i * nbf + j] + overlap[j * nbf + i]);
    }
  }
  const auto s_eig = tensor::cpu_symmetric_eigen(std::move(s_sym), nbf, plan);
  std::vector<double> u_scaled(nbf * nbf, 0.0);
  for (std::size_t k = 0; k < nbf; ++k) {
    const double w = s_eig.values[k] > 0.0 ? std::sqrt(s_eig.values[k]) : 0.0;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      u_scaled[mu * nbf + k] = s_eig.vectors[mu * nbf + k] * w;
    }
  }
  std::vector<double> s_sqrt(nbf * nbf, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, u_scaled.data(), s_eig.vectors.data(), s_sqrt.data(),
                   1.0, 0.0, plan);

  std::vector<double> c_occ(nbf * n_occ, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ[mu * n_occ + i] = mo_coefficients[mu * n_mo + i];
    }
  }
  std::vector<double> c_low(nbf * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, s_sqrt.data(), c_occ.data(), c_low.data(), 1.0, 0.0,
                   plan);

  const std::size_t n_groups = groups.size();
  // Löwdin shell weights weights[i][g * 3 + l] for l in {0, 1, 2}.
  std::vector<double> weights(n_occ * n_groups * 3, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const auto [g, l] = ao_bucket[mu];
    if (l >= 3) continue;
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double v = c_low[mu * n_occ + i];
      weights[i * (n_groups * 3) + g * 3 + l] += v * v;
    }
  }

  std::vector<bool> chosen(n_occ, false);
  double min_weight = 1.0;
  for (std::size_t g = 0; g < n_groups; ++g) {
    for (std::size_t l = 0; l < 3; ++l) {
      const std::size_t k_need = needed_per_group[g][l];
      if (k_need == 0) continue;
      std::vector<std::size_t> candidates;
      for (std::size_t i = 0; i < n_occ; ++i) {
        if (chosen[i]) continue;
        const double w = weights[i * (n_groups * 3) + g * 3 + l];
        if (w > 0.5) {
          candidates.push_back(i);
        }
      }
      if (candidates.size() < k_need) {
        std::ostringstream oss;
        oss << "Shell-character frozen-core selection could not identify " << k_need
            << " core orbitals for (Z=" << groups[g].first << ", ecp=" << groups[g].second
            << ", l=" << l << ")";
        if (spin_label != nullptr && spin_label[0] != '\0') {
          oss << " in " << spin_label << " spin";
        }
        oss << ": found only " << candidates.size() << " orbitals with majority Löwdin weight";
        throw std::invalid_argument(oss.str());
      }
      std::stable_sort(candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
        return orbital_energies[a] < orbital_energies[b];
      });
      for (std::size_t c = 0; c < k_need; ++c) {
        const std::size_t idx = candidates[c];
        chosen[idx] = true;
        res.frozen_indices.push_back(idx);
        min_weight = std::min(min_weight, weights[idx * (n_groups * 3) + g * 3 + l]);
      }
    }
  }

  std::sort(res.frozen_indices.begin(), res.frozen_indices.end());
  for (std::size_t i = 0; i < n_occ; ++i) {
    if (!chosen[i]) res.active_indices.push_back(i);
  }
  res.min_core_shell_weight = min_weight;
  res.is_prefix = is_prefix_frozen_set(res.frozen_indices);

  // Verify energy separation between every selected frozen orbital and every active orbital.
  double min_gap = std::numeric_limits<double>::infinity();
  std::size_t worst_f = 0, worst_a = 0;
  for (std::size_t f : res.frozen_indices) {
    for (std::size_t a : res.active_indices) {
      const double gap = std::abs(orbital_energies[a] - orbital_energies[f]);
      if (gap < min_gap) {
        min_gap = gap;
        worst_f = f;
        worst_a = a;
      }
    }
  }
  res.min_frozen_active_gap_eh = std::isfinite(min_gap) ? min_gap : 0.0;
  if (min_gap_eh > 0.0 && !res.frozen_indices.empty() &&
      (!std::isfinite(min_gap) || min_gap < min_gap_eh)) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "Shell-character frozen-core selection has near-degenerate frozen-active pair ("
        << worst_f << ", " << worst_a << "): |dE| = " << min_gap << " Eh < " << std::setprecision(4)
        << min_gap_eh << " Eh";
    if (spin_label != nullptr && spin_label[0] != '\0') {
      oss << " (" << spin_label << " spin)";
    }
    throw std::invalid_argument(oss.str());
  }
  return res;
}

DeltaCvResult compute_delta_cv_df_mp2_cpu(const core::System& obs_system,
                                          const core::System& df_aux_system,
                                          const F12CorrectionOptions& options) {
  const bool separate_jk_corr = (options.df_jk_aux_system != nullptr);
  const core::System& jk_aux_system = separate_jk_corr ? *options.df_jk_aux_system : df_aux_system;
  if (options.host_memory_budget_bytes > 0) {
    const std::size_t nbf_est = molecule::ao_count(obs_system);
    const std::size_t max_naux =
        std::max(molecule::ao_count(jk_aux_system), molecule::ao_count(df_aux_system));
    const std::size_t req_bytes = 2 * sizeof(double) * nbf_est * nbf_est * max_naux;
    if (req_bytes > options.host_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                "F12 host budget exceeded in f12_delta_cv_cpu: required " +
                                    std::to_string(req_bytes) + " bytes > budget " +
                                    std::to_string(options.host_memory_budget_bytes) + " bytes");
    }
  }
  const auto one_e = integrals::build_integrals(obs_system, options.compute_forces, false);
  const auto df_jk = integrals::build_density_fitting_integrals(obs_system, jk_aux_system,
                                                                /*include_derivatives=*/false, 0.0);
  integrals::DensityFittingIntegralData df_corr_owned;
  integrals::DensityFittingMetricFactor j_spec_corr_owned;
  if (separate_jk_corr) {
    df_corr_owned = integrals::build_density_fitting_integrals(obs_system, df_aux_system,
                                                               /*include_derivatives=*/false, 0.0);
    j_spec_corr_owned = build_metric_spectral(df_corr_owned.metric, df_corr_owned.naux,
                                              options.metric_relative_threshold,
                                              options.compute_forces, options.linalg_plan);
  }
  const auto& df_corr = separate_jk_corr ? df_corr_owned : df_jk;

  if (options.unrestricted || obs_system.multiplicity != 1) {
    const auto ref = solve_open_shell_df_uhf_with_hcore(
        obs_system, jk_aux_system, df_jk, one_e.nbf, one_e.nuclear_repulsion,
        one_e.nuclear_repulsion_derivative, one_e.overlap, one_e.overlap_derivative, one_e.hcore,
        one_e.hcore_derivative, options);
    const auto& j_spec_corr = separate_jk_corr ? j_spec_corr_owned : ref.j_spec;
    std::vector<double> b_mo_corr_a_owned, b_mo_corr_b_owned;
    if (separate_jk_corr) {
      b_mo_corr_a_owned = build_corr_b_mo_cpu(df_corr, j_spec_corr, ref.c_alpha, ref.nbf, ref.n_mo,
                                              options.linalg_plan);
      b_mo_corr_b_owned = build_corr_b_mo_cpu(df_corr, j_spec_corr, ref.c_beta, ref.nbf, ref.n_mo,
                                              options.linalg_plan);
    }
    const auto& b_mo_corr_a = separate_jk_corr ? b_mo_corr_a_owned : ref.b_mo_alpha;
    const auto& b_mo_corr_b = separate_jk_corr ? b_mo_corr_b_owned : ref.b_mo_beta;

    const auto& exp_val_b = options.frozen_valence_indices_beta.empty()
                                ? options.frozen_valence_indices
                                : options.frozen_valence_indices_beta;
    const auto& exp_cv_b = options.frozen_cv_indices_beta.empty() ? options.frozen_cv_indices
                                                                  : options.frozen_cv_indices_beta;
    const auto frz_val_a = resolve_correction_frozen_indices(
        obs_system, one_e.overlap, ref.c_alpha, ref.eps_alpha, ref.n_occ_alpha,
        options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
        options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
        options.linalg_plan, "alpha");
    const auto frz_val_b = resolve_correction_frozen_indices(
        obs_system, one_e.overlap, ref.c_beta, ref.eps_beta, ref.n_occ_beta, exp_val_b,
        options.n_frozen_valence, options.frozen_core_policy,
        options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
        options.linalg_plan, "beta");
    const auto frz_cv_a = resolve_correction_frozen_indices(
        obs_system, one_e.overlap, ref.c_alpha, ref.eps_alpha, ref.n_occ_alpha,
        options.frozen_cv_indices, options.n_frozen_cv, options.cv_frozen_core_policy,
        options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
        options.linalg_plan, "alpha");
    const auto frz_cv_b = resolve_correction_frozen_indices(
        obs_system, one_e.overlap, ref.c_beta, ref.eps_beta, ref.n_occ_beta, exp_cv_b,
        options.n_frozen_cv, options.cv_frozen_core_policy, options.use_shell_character_frozen_core,
        options.frozen_core_min_shell_gap_eh, options.linalg_plan, "beta");
    validate_cv_subset_of_valence(frz_cv_a, frz_val_a, "DF-UMP2 ΔCV alpha");
    validate_cv_subset_of_valence(frz_cv_b, frz_val_b, "DF-UMP2 ΔCV beta");

    const bool identical_spaces = (frz_cv_a == frz_val_a && frz_cv_b == frz_val_b);
    const auto val = evaluate_frozen_core_df_ump2_corr(
        obs_system, jk_aux_system, df_aux_system, ref, df_jk, df_corr, j_spec_corr, b_mo_corr_a,
        b_mo_corr_b, separate_jk_corr, one_e.overlap_derivative, one_e.hcore_derivative, frz_val_a,
        frz_val_b, options.compute_forces, options.linalg_plan);
    const auto cv = identical_spaces
                        ? val
                        : evaluate_frozen_core_df_ump2_corr(
                              obs_system, jk_aux_system, df_aux_system, ref, df_jk, df_corr,
                              j_spec_corr, b_mo_corr_a, b_mo_corr_b, separate_jk_corr,
                              one_e.overlap_derivative, one_e.hcore_derivative, frz_cv_a, frz_cv_b,
                              options.compute_forces, options.linalg_plan);

    DeltaCvResult out;
    out.hf_energy = ref.hf_energy;
    out.mp2_valence_energy = val.corr_energy;
    out.mp2_cv_energy = cv.corr_energy;
    out.delta_cv_energy = identical_spaces ? 0.0 : (cv.corr_energy - val.corr_energy);
    out.is_unrestricted = true;
    out.n_occ = ref.n_occ_alpha;
    out.n_occ_alpha = ref.n_occ_alpha;
    out.n_occ_beta = ref.n_occ_beta;
    out.n_obs_ao = ref.nbf;
    out.n_frozen_valence = frz_val_a.size();
    out.n_frozen_cv = frz_cv_a.size();
    out.mo_coefficients_obs = ref.c_alpha;
    out.mo_coefficients_obs_beta = ref.c_beta;
    out.frozen_valence_indices = frz_val_a;
    out.frozen_valence_indices_beta = frz_val_b;
    out.frozen_cv_indices = frz_cv_a;
    out.frozen_cv_indices_beta = frz_cv_b;
    const auto gap_a =
        measure_frozen_core_boundary_gap_eh(ref.eps_alpha, ref.n_occ_alpha, frz_val_a);
    const auto gap_b = measure_frozen_core_boundary_gap_eh(ref.eps_beta, ref.n_occ_beta, frz_val_b);
    if (gap_a.has_value() && gap_b.has_value()) {
      out.has_boundary_shell_gap = true;
      out.boundary_shell_gap_eh = std::min(*gap_a, *gap_b);
    } else if (gap_a.has_value()) {
      out.has_boundary_shell_gap = true;
      out.boundary_shell_gap_eh = *gap_a;
    } else if (gap_b.has_value()) {
      out.has_boundary_shell_gap = true;
      out.boundary_shell_gap_eh = *gap_b;
    }
    out.stability_restarts = ref.stability_restarts;
    out.internal_stability = ref.internal_stability;
    if (options.compute_forces) {
      if (identical_spaces) {
        out.mp2_valence_forces = val.corr_forces;
        out.mp2_cv_forces = val.corr_forces;
        out.delta_cv_forces.assign(val.corr_forces.size(), 0.0);
      } else {
        out.mp2_valence_forces = val.corr_forces;
        out.mp2_cv_forces = cv.corr_forces;
        out.delta_cv_forces.resize(cv.corr_forces.size());
        for (std::size_t c = 0; c < cv.corr_forces.size(); ++c) {
          out.delta_cv_forces[c] = cv.corr_forces[c] - val.corr_forces[c];
        }
      }
    }
    return out;
  }

  // Converge ONE shared DF-RHF determinant and evaluate both active spaces on it (#3205).
  const auto ref = solve_closed_shell_df_rhf_with_hcore(
      obs_system, jk_aux_system, df_jk, one_e.nbf, one_e.nuclear_repulsion,
      one_e.nuclear_repulsion_derivative, one_e.overlap, one_e.overlap_derivative, one_e.hcore,
      one_e.hcore_derivative, options);
  const auto& j_spec_corr = separate_jk_corr ? j_spec_corr_owned : ref.j_spec;
  std::vector<double> b_mo_corr_owned;
  if (separate_jk_corr) {
    b_mo_corr_owned =
        build_corr_b_mo_cpu(df_corr, j_spec_corr, ref.c_mo, ref.nbf, ref.n_mo, options.linalg_plan);
  }
  const auto& b_mo_corr = separate_jk_corr ? b_mo_corr_owned : ref.b_mo;

  const auto frz_val = resolve_correction_frozen_indices(
      obs_system, one_e.overlap, ref.c_mo, ref.eps, ref.n_occ, options.frozen_valence_indices,
      options.n_frozen_valence, options.frozen_core_policy, options.use_shell_character_frozen_core,
      options.frozen_core_min_shell_gap_eh, options.linalg_plan, "rhf");
  const auto frz_cv = resolve_correction_frozen_indices(
      obs_system, one_e.overlap, ref.c_mo, ref.eps, ref.n_occ, options.frozen_cv_indices,
      options.n_frozen_cv, options.cv_frozen_core_policy, options.use_shell_character_frozen_core,
      options.frozen_core_min_shell_gap_eh, options.linalg_plan, "rhf");
  validate_cv_subset_of_valence(frz_cv, frz_val, "DF-MP2 ΔCV");

  const bool identical_spaces = (frz_cv == frz_val);
  const auto val = evaluate_frozen_core_df_mp2_corr(
      obs_system, jk_aux_system, df_aux_system, ref, df_jk, df_corr, j_spec_corr, b_mo_corr,
      separate_jk_corr, one_e.overlap_derivative, one_e.hcore_derivative, frz_val,
      options.compute_forces, options.use_minres_cphf, options.linalg_plan);
  // When valence and core-valence frozen spaces coincide (e.g. Na/Mg/Al with Z <= 13
  // 1s-only frozen core), ΔCV vanishes identically without redundant MP2/CPHF work (#3529).
  const auto cv =
      identical_spaces
          ? val
          : evaluate_frozen_core_df_mp2_corr(
                obs_system, jk_aux_system, df_aux_system, ref, df_jk, df_corr, j_spec_corr,
                b_mo_corr, separate_jk_corr, one_e.overlap_derivative, one_e.hcore_derivative,
                frz_cv, options.compute_forces, options.use_minres_cphf, options.linalg_plan);

  DeltaCvResult out;
  out.hf_energy = ref.hf_energy;
  out.mp2_valence_energy = val.corr_energy;
  out.mp2_cv_energy = cv.corr_energy;
  out.delta_cv_energy = identical_spaces ? 0.0 : (cv.corr_energy - val.corr_energy);
  out.is_unrestricted = false;
  out.n_occ = ref.n_occ;
  out.n_occ_alpha = ref.n_occ;
  out.n_occ_beta = ref.n_occ;
  out.n_obs_ao = ref.nbf;
  out.n_frozen_valence = frz_val.size();
  out.n_frozen_cv = frz_cv.size();
  out.mo_coefficients_obs = ref.c_mo;
  out.frozen_valence_indices = frz_val;
  out.frozen_cv_indices = frz_cv;
  if (const auto gap = measure_frozen_core_boundary_gap_eh(ref.eps, ref.n_occ, frz_val);
      gap.has_value()) {
    out.has_boundary_shell_gap = true;
    out.boundary_shell_gap_eh = *gap;
  }
  out.stability_restarts = ref.stability_restarts;
  out.internal_stability = ref.internal_stability;
  if (options.compute_forces) {
    out.mp2_valence_forces = val.corr_forces;
    out.mp2_cv_forces = cv.corr_forces;
    out.delta_cv_forces.assign(cv.corr_forces.size(), 0.0);
    if (!identical_spaces) {
      for (std::size_t c = 0; c < cv.corr_forces.size(); ++c) {
        out.delta_cv_forces[c] = cv.corr_forces[c] - val.corr_forces[c];
      }
    }
  }
  return out;
}

DeltaSrResult compute_delta_sr_df_mp2_cpu(const core::System& obs_system,
                                          const core::System& df_aux_system,
                                          const F12CorrectionOptions& options) {
  if (options.host_memory_budget_bytes > 0) {
    const core::System& jk_aux_check =
        (options.df_jk_aux_system != nullptr) ? *options.df_jk_aux_system : df_aux_system;
    const std::size_t nbf_est = molecule::ao_count(obs_system);
    const std::size_t max_naux =
        std::max(molecule::ao_count(jk_aux_check), molecule::ao_count(df_aux_system));
    const std::size_t req_bytes = 2 * sizeof(double) * nbf_est * nbf_est * max_naux;
    if (req_bytes > options.host_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                "F12 host budget exceeded in f12_delta_sr_cpu: required " +
                                    std::to_string(req_bytes) + " bytes > budget " +
                                    std::to_string(options.host_memory_budget_bytes) + " bytes");
    }
  }
  integrals::X2c1eState owned_x2c;
  const integrals::X2c1eState* x2c_ptr = options.retained_x2c_state;
  if (x2c_ptr == nullptr) {
    auto x2c_opts = options.x2c;
    x2c_opts.linalg_plan = options.linalg_plan;
    owned_x2c = integrals::build_x2c_1e_state(obs_system, options.compute_forces, x2c_opts);
    x2c_ptr = &owned_x2c;
  } else if (options.compute_forces && x2c_ptr->hcore_x2c_derivative.empty()) {
    throw std::invalid_argument(
        "retained X2c1eState passed to ΔSR with compute_forces=true lacks nuclear derivatives");
  }
  const integrals::X2c1eState& x2c = *x2c_ptr;
  const bool separate_jk_corr = (options.df_jk_aux_system != nullptr);
  const core::System& jk_aux_system = separate_jk_corr ? *options.df_jk_aux_system : df_aux_system;
  const auto df_jk = integrals::build_density_fitting_integrals(obs_system, jk_aux_system,
                                                                /*include_derivatives=*/false, 0.0);
  integrals::DensityFittingIntegralData df_corr_owned;
  integrals::DensityFittingMetricFactor j_spec_corr_owned;
  if (separate_jk_corr) {
    df_corr_owned = integrals::build_density_fitting_integrals(obs_system, df_aux_system,
                                                               /*include_derivatives=*/false, 0.0);
    j_spec_corr_owned = build_metric_spectral(df_corr_owned.metric, df_corr_owned.naux,
                                              options.metric_relative_threshold,
                                              options.compute_forces, options.linalg_plan);
  }
  const auto& df_corr = separate_jk_corr ? df_corr_owned : df_jk;

  if (options.unrestricted || obs_system.multiplicity != 1) {
    const auto ref_nr = solve_open_shell_df_uhf_with_hcore(
        obs_system, jk_aux_system, df_jk, x2c.nbf, x2c.nuclear_repulsion,
        x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_nonrel,
        x2c.hcore_nonrel_derivative, options);
    F12CorrectionOptions x2c_scf_opts = options;
    x2c_scf_opts.initial_density_alpha = ref_nr.d_alpha;
    x2c_scf_opts.initial_density_beta = ref_nr.d_beta;
    ConvergedDfUhfReference ref_x2c;
    bool x2c_warm_used = true;
    try {
      ref_x2c = solve_open_shell_df_uhf_with_hcore(
          obs_system, jk_aux_system, df_jk, x2c.nbf, x2c.nuclear_repulsion,
          x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_x2c,
          x2c.hcore_x2c_derivative, x2c_scf_opts);
    } catch (const std::runtime_error&) {
      x2c_warm_used = false;
      x2c_scf_opts.initial_density_alpha.clear();
      x2c_scf_opts.initial_density_beta.clear();
      ref_x2c = solve_open_shell_df_uhf_with_hcore(
          obs_system, jk_aux_system, df_jk, x2c.nbf, x2c.nuclear_repulsion,
          x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_x2c,
          x2c.hcore_x2c_derivative, x2c_scf_opts);
    }

    const auto& j_spec_corr_nr = separate_jk_corr ? j_spec_corr_owned : ref_nr.j_spec;
    const auto& j_spec_corr_x2c = separate_jk_corr ? j_spec_corr_owned : ref_x2c.j_spec;
    std::vector<double> b_nr_a_own, b_nr_b_own, b_x2c_a_own, b_x2c_b_own;
    if (separate_jk_corr) {
      b_nr_a_own = build_corr_b_mo_cpu(df_corr, j_spec_corr_nr, ref_nr.c_alpha, ref_nr.nbf,
                                       ref_nr.n_mo, options.linalg_plan);
      b_nr_b_own = build_corr_b_mo_cpu(df_corr, j_spec_corr_nr, ref_nr.c_beta, ref_nr.nbf,
                                       ref_nr.n_mo, options.linalg_plan);
      b_x2c_a_own = build_corr_b_mo_cpu(df_corr, j_spec_corr_x2c, ref_x2c.c_alpha, ref_x2c.nbf,
                                        ref_x2c.n_mo, options.linalg_plan);
      b_x2c_b_own = build_corr_b_mo_cpu(df_corr, j_spec_corr_x2c, ref_x2c.c_beta, ref_x2c.nbf,
                                        ref_x2c.n_mo, options.linalg_plan);
    }

    const auto& exp_val_b = options.frozen_valence_indices_beta.empty()
                                ? options.frozen_valence_indices
                                : options.frozen_valence_indices_beta;
    const auto frz_nr_a = resolve_correction_frozen_indices(
        obs_system, x2c.overlap, ref_nr.c_alpha, ref_nr.eps_alpha, ref_nr.n_occ_alpha,
        options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
        options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
        options.linalg_plan, "alpha-nr");
    const auto frz_nr_b = resolve_correction_frozen_indices(
        obs_system, x2c.overlap, ref_nr.c_beta, ref_nr.eps_beta, ref_nr.n_occ_beta, exp_val_b,
        options.n_frozen_valence, options.frozen_core_policy,
        options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
        options.linalg_plan, "beta-nr");
    const auto frz_x2c_a = resolve_correction_frozen_indices(
        obs_system, x2c.overlap, ref_x2c.c_alpha, ref_x2c.eps_alpha, ref_x2c.n_occ_alpha,
        options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
        options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
        options.linalg_plan, "alpha-x2c");
    const auto frz_x2c_b = resolve_correction_frozen_indices(
        obs_system, x2c.overlap, ref_x2c.c_beta, ref_x2c.eps_beta, ref_x2c.n_occ_beta, exp_val_b,
        options.n_frozen_valence, options.frozen_core_policy,
        options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
        options.linalg_plan, "beta-x2c");

    const auto mp2_nr = evaluate_frozen_core_df_ump2_corr(
        obs_system, jk_aux_system, df_aux_system, ref_nr, df_jk, df_corr, j_spec_corr_nr,
        separate_jk_corr ? b_nr_a_own : ref_nr.b_mo_alpha,
        separate_jk_corr ? b_nr_b_own : ref_nr.b_mo_beta, separate_jk_corr, x2c.overlap_derivative,
        x2c.hcore_nonrel_derivative, frz_nr_a, frz_nr_b, options.compute_forces,
        options.linalg_plan);
    const auto mp2_x2c = evaluate_frozen_core_df_ump2_corr(
        obs_system, jk_aux_system, df_aux_system, ref_x2c, df_jk, df_corr, j_spec_corr_x2c,
        separate_jk_corr ? b_x2c_a_own : ref_x2c.b_mo_alpha,
        separate_jk_corr ? b_x2c_b_own : ref_x2c.b_mo_beta, separate_jk_corr,
        x2c.overlap_derivative, x2c.hcore_x2c_derivative, frz_x2c_a, frz_x2c_b,
        options.compute_forces, options.linalg_plan);

    DeltaSrResult out;
    out.is_unrestricted = true;
    out.n_occ = ref_nr.n_occ_alpha;
    out.n_occ_alpha = ref_nr.n_occ_alpha;
    out.n_occ_beta = ref_nr.n_occ_beta;
    out.n_obs_ao = ref_nr.nbf;
    out.mo_coefficients_obs_nonrel = ref_nr.c_alpha;
    out.mo_coefficients_obs_nonrel_beta = ref_nr.c_beta;
    out.mo_coefficients_obs_x2c = ref_x2c.c_alpha;
    out.mo_coefficients_obs_x2c_beta = ref_x2c.c_beta;
    out.frozen_indices_nonrel = frz_nr_a;
    out.frozen_indices_nonrel_beta = frz_nr_b;
    out.frozen_indices_x2c = frz_x2c_a;
    out.frozen_indices_x2c_beta = frz_x2c_b;
    auto combine_gaps = [](std::optional<double> a, std::optional<double> b, bool& has_out,
                           double& val_out) {
      if (a.has_value() && b.has_value()) {
        has_out = true;
        val_out = std::min(*a, *b);
      } else if (a.has_value()) {
        has_out = true;
        val_out = *a;
      } else if (b.has_value()) {
        has_out = true;
        val_out = *b;
      }
    };
    combine_gaps(
        measure_frozen_core_boundary_gap_eh(ref_nr.eps_alpha, ref_nr.n_occ_alpha, frz_nr_a),
        measure_frozen_core_boundary_gap_eh(ref_nr.eps_beta, ref_nr.n_occ_beta, frz_nr_b),
        out.has_boundary_shell_gap_nonrel, out.boundary_shell_gap_eh_nonrel);
    combine_gaps(
        measure_frozen_core_boundary_gap_eh(ref_x2c.eps_alpha, ref_x2c.n_occ_alpha, frz_x2c_a),
        measure_frozen_core_boundary_gap_eh(ref_x2c.eps_beta, ref_x2c.n_occ_beta, frz_x2c_b),
        out.has_boundary_shell_gap_x2c, out.boundary_shell_gap_eh_x2c);
    out.stability_restarts_nonrel = ref_nr.stability_restarts;
    out.internal_stability_nonrel = ref_nr.internal_stability;
    out.stability_restarts_x2c = ref_x2c.stability_restarts;
    out.internal_stability_x2c = ref_x2c.internal_stability;
    out.hf_nonrel_energy = ref_nr.hf_energy;
    out.hf_x2c_energy = ref_x2c.hf_energy;
    out.delta_sr_hf_energy = ref_x2c.hf_energy - ref_nr.hf_energy;
    out.mp2_nonrel_energy = mp2_nr.corr_energy;
    out.mp2_x2c_energy = mp2_x2c.corr_energy;
    out.delta_sr_mp2_corr_energy = mp2_x2c.corr_energy - mp2_nr.corr_energy;
    out.delta_sr_total_energy = out.delta_sr_hf_energy + out.delta_sr_mp2_corr_energy;
    out.scf_iterations_nonrel = ref_nr.scf_iterations;
    out.scf_iterations_x2c = ref_x2c.scf_iterations;
    out.x2c_used_warm_start = x2c_warm_used;
    if (options.compute_forces) {
      const std::size_t ncoord = ref_nr.hf_forces.size();
      out.delta_sr_hf_forces.resize(ncoord);
      out.total_nonrel_forces.resize(ncoord);
      out.total_x2c_forces.resize(ncoord);
      out.delta_sr_total_forces.resize(ncoord);
      for (std::size_t c = 0; c < ncoord; ++c) {
        out.delta_sr_hf_forces[c] = ref_x2c.hf_forces[c] - ref_nr.hf_forces[c];
        out.total_nonrel_forces[c] = ref_nr.hf_forces[c] + mp2_nr.corr_forces[c];
        out.total_x2c_forces[c] = ref_x2c.hf_forces[c] + mp2_x2c.corr_forces[c];
        out.delta_sr_total_forces[c] = out.total_x2c_forces[c] - out.total_nonrel_forces[c];
      }
    }
    return out;
  }

  // Converge nonrelativistic DF-RHF first, then warm-start the spin-free X2C-1e/DLU-X2C-1e
  // DF-RHF solve from the converged NR density (with safe cold fallback, #3531).
  const auto ref_nr = solve_closed_shell_df_rhf_with_hcore(
      obs_system, jk_aux_system, df_jk, x2c.nbf, x2c.nuclear_repulsion,
      x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_nonrel,
      x2c.hcore_nonrel_derivative, options);
  F12CorrectionOptions x2c_scf_opts = options;
  x2c_scf_opts.initial_density = ref_nr.d_hf;
  ConvergedDfRhfReference ref_x2c;
  bool x2c_warm_used = true;
  try {
    ref_x2c = solve_closed_shell_df_rhf_with_hcore(
        obs_system, jk_aux_system, df_jk, x2c.nbf, x2c.nuclear_repulsion,
        x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_x2c,
        x2c.hcore_x2c_derivative, x2c_scf_opts);
  } catch (const std::runtime_error&) {
    x2c_warm_used = false;
    x2c_scf_opts.initial_density.clear();
    ref_x2c = solve_closed_shell_df_rhf_with_hcore(
        obs_system, jk_aux_system, df_jk, x2c.nbf, x2c.nuclear_repulsion,
        x2c.nuclear_repulsion_derivative, x2c.overlap, x2c.overlap_derivative, x2c.hcore_x2c,
        x2c.hcore_x2c_derivative, x2c_scf_opts);
  }

  const auto& j_spec_corr_nr = separate_jk_corr ? j_spec_corr_owned : ref_nr.j_spec;
  const auto& j_spec_corr_x2c = separate_jk_corr ? j_spec_corr_owned : ref_x2c.j_spec;
  std::vector<double> b_nr_own, b_x2c_own;
  if (separate_jk_corr) {
    b_nr_own = build_corr_b_mo_cpu(df_corr, j_spec_corr_nr, ref_nr.c_mo, ref_nr.nbf, ref_nr.n_mo,
                                   options.linalg_plan);
    b_x2c_own = build_corr_b_mo_cpu(df_corr, j_spec_corr_x2c, ref_x2c.c_mo, ref_x2c.nbf,
                                    ref_x2c.n_mo, options.linalg_plan);
  }

  const auto frz_nr = resolve_correction_frozen_indices(
      obs_system, x2c.overlap, ref_nr.c_mo, ref_nr.eps, ref_nr.n_occ,
      options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "rhf-nr");
  const auto frz_x2c = resolve_correction_frozen_indices(
      obs_system, x2c.overlap, ref_x2c.c_mo, ref_x2c.eps, ref_x2c.n_occ,
      options.frozen_valence_indices, options.n_frozen_valence, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "rhf-x2c");

  const auto mp2_nr = evaluate_frozen_core_df_mp2_corr(
      obs_system, jk_aux_system, df_aux_system, ref_nr, df_jk, df_corr, j_spec_corr_nr,
      separate_jk_corr ? b_nr_own : ref_nr.b_mo, separate_jk_corr, x2c.overlap_derivative,
      x2c.hcore_nonrel_derivative, frz_nr, options.compute_forces, options.use_minres_cphf,
      options.linalg_plan);
  const auto mp2_x2c = evaluate_frozen_core_df_mp2_corr(
      obs_system, jk_aux_system, df_aux_system, ref_x2c, df_jk, df_corr, j_spec_corr_x2c,
      separate_jk_corr ? b_x2c_own : ref_x2c.b_mo, separate_jk_corr, x2c.overlap_derivative,
      x2c.hcore_x2c_derivative, frz_x2c, options.compute_forces, options.use_minres_cphf,
      options.linalg_plan);

  DeltaSrResult out;
  out.is_unrestricted = false;
  out.n_occ = ref_nr.n_occ;
  out.n_occ_alpha = ref_nr.n_occ;
  out.n_occ_beta = ref_nr.n_occ;
  out.n_obs_ao = ref_nr.nbf;
  out.mo_coefficients_obs_nonrel = ref_nr.c_mo;
  out.mo_coefficients_obs_x2c = ref_x2c.c_mo;
  out.frozen_indices_nonrel = frz_nr;
  out.frozen_indices_x2c = frz_x2c;
  if (const auto gap = measure_frozen_core_boundary_gap_eh(ref_nr.eps, ref_nr.n_occ, frz_nr);
      gap.has_value()) {
    out.has_boundary_shell_gap_nonrel = true;
    out.boundary_shell_gap_eh_nonrel = *gap;
  }
  if (const auto gap = measure_frozen_core_boundary_gap_eh(ref_x2c.eps, ref_x2c.n_occ, frz_x2c);
      gap.has_value()) {
    out.has_boundary_shell_gap_x2c = true;
    out.boundary_shell_gap_eh_x2c = *gap;
  }
  out.stability_restarts_nonrel = ref_nr.stability_restarts;
  out.internal_stability_nonrel = ref_nr.internal_stability;
  out.stability_restarts_x2c = ref_x2c.stability_restarts;
  out.internal_stability_x2c = ref_x2c.internal_stability;
  out.hf_nonrel_energy = ref_nr.hf_energy;
  out.hf_x2c_energy = ref_x2c.hf_energy;
  out.delta_sr_hf_energy = ref_x2c.hf_energy - ref_nr.hf_energy;
  out.mp2_nonrel_energy = mp2_nr.corr_energy;
  out.mp2_x2c_energy = mp2_x2c.corr_energy;
  out.delta_sr_mp2_corr_energy = mp2_x2c.corr_energy - mp2_nr.corr_energy;
  out.delta_sr_total_energy = out.delta_sr_hf_energy + out.delta_sr_mp2_corr_energy;
  out.scf_iterations_nonrel = ref_nr.scf_iterations;
  out.scf_iterations_x2c = ref_x2c.scf_iterations;
  out.x2c_used_warm_start = x2c_warm_used;

  if (options.compute_forces) {
    const std::size_t ncoord = ref_nr.hf_forces.size();
    out.delta_sr_hf_forces.resize(ncoord);
    out.total_nonrel_forces.resize(ncoord);
    out.total_x2c_forces.resize(ncoord);
    out.delta_sr_total_forces.resize(ncoord);
    for (std::size_t c = 0; c < ncoord; ++c) {
      out.delta_sr_hf_forces[c] = ref_x2c.hf_forces[c] - ref_nr.hf_forces[c];
      out.total_nonrel_forces[c] = ref_nr.hf_forces[c] + mp2_nr.corr_forces[c];
      out.total_x2c_forces[c] = ref_x2c.hf_forces[c] + mp2_x2c.corr_forces[c];
      out.delta_sr_total_forces[c] = out.total_x2c_forces[c] - out.total_nonrel_forces[c];
    }
  }
  return out;
}

TPlusResult compute_tplus_correction_cpu(std::span<const double> mp2_occ,
                                         std::span<const double> f12_increment_occ,
                                         std::span<const double> triples_occ,
                                         std::span<const bool> inactive_mask) {
  const std::size_t n = mp2_occ.size();
  if (f12_increment_occ.size() != n || triples_occ.size() != n) {
    throw std::invalid_argument("(T+) occupied partition vectors must have equal length");
  }
  if (!inactive_mask.empty() && inactive_mask.size() != n) {
    throw std::invalid_argument("(T+) inactive_mask length must match occupied count");
  }

  std::vector<std::size_t> active_indices;
  std::vector<double> mp2_act, f12_act, trip_act;
  active_indices.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double m = mp2_occ[i];
    const double f = f12_increment_occ[i];
    const double t = triples_occ[i];
    if (!std::isfinite(m) || !std::isfinite(f) || !std::isfinite(t)) {
      throw std::invalid_argument("(T+) occupied inputs must be finite");
    }
    const bool inactive = !inactive_mask.empty() && inactive_mask[i];
    if (inactive) {
      if (m != 0.0 || f != 0.0 || t != 0.0) {
        throw std::invalid_argument("(T+) structurally inactive orbital has nonzero contribution");
      }
      continue;
    }
    if (m == 0.0) {
      throw std::invalid_argument("(T+) active orbital has singular zero MP2 denominator");
    }
    active_indices.push_back(i);
    mp2_act.push_back(m);
    f12_act.push_back(f);
    trip_act.push_back(t);
  }

  TPlusResult out;
  out.mp2_cotangent.assign(n, 0.0);
  out.f12_cotangent.assign(n, 0.0);
  out.triples_cotangent.assign(n, 0.0);
  const std::size_t n_act = active_indices.size();
  if (n_act == 0) {
    return out;
  }

  const std::size_t arena_elems = cc::tplus_aot::tplus_arena_elements(n_act);
  std::vector<double> arena(arena_elems, 0.0);
  cc::tplus_aot::tplus_Inputs inp{};
  inp.f12_increment = f12_act.data();
  inp.mp2 = mp2_act.data();
  inp.triples = trip_act.data();
  const auto res =
      cc::tplus_aot::run_tplus_cpu(n_act, inp, arena.data(), arena.size(), dispatch_corr_gemm);
  out.energy = *res.energy;
  out.contraction_work = cc::tplus_aot::tplus_contraction_work(n_act);
  for (std::size_t k = 0; k < n_act; ++k) {
    const std::size_t idx = active_indices[k];
    out.mp2_cotangent[idx] = res.mp2_cotangent[k];
    out.f12_cotangent[idx] = res.f12_cotangent[k];
    out.triples_cotangent[idx] = res.triples_cotangent[k];
  }
  return out;
}

KohnTf12EnergyResult compute_kohn_tf12_energy_cpu(
    std::size_t n_occ, std::size_t n_vir, std::size_t n_cabs, std::span<const double> eps_occ,
    std::span<const double> eps_vir, std::span<const double> eps_cabs, std::span<const double> t1,
    std::span<const double> t2, std::span<const double> v_ovov, std::span<const double> v_vvvo,
    std::span<const double> v_ooov, std::span<const double> f_virt_cabs,
    std::span<const double> c_tilde, std::span<const double> w_cabs, std::span<const double> v_cabs,
    bool is_closed_shell_singlet, bool request_forces, const tensor::CpuLinalgPlan& linalg_plan,
    const KohnTf12CabsTripleProvider& cabs_triple_provider) {
  if (!is_closed_shell_singlet) {
    throw std::invalid_argument("Köhn (T)-F12 is restricted to closed-shell RHF singlets (#3202)");
  }
  if (request_forces) {
    throw std::invalid_argument(
        "Köhn (T)-F12 is energy-only; explicit (T)-F12 nuclear forces are unsupported (#3202)");
  }
  if (n_occ == 0 || n_vir == 0) {
    throw std::invalid_argument("Köhn (T)-F12 requires positive n_occ and n_vir");
  }
  auto checked_mul = [](std::size_t a, std::size_t b) -> std::size_t {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
      throw std::invalid_argument("Köhn (T)-F12 tensor extent overflow");
    }
    return a * b;
  };
  const std::size_t oo = checked_mul(n_occ, n_occ);
  const std::size_t ooo = checked_mul(oo, n_occ);
  const std::size_t ov = checked_mul(n_occ, n_vir);
  const std::size_t vv = checked_mul(n_vir, n_vir);
  const std::size_t vvv = checked_mul(vv, n_vir);
  const std::size_t t2_size = checked_mul(oo, vv);
  const std::size_t ovov_size = checked_mul(ov, ov);
  const std::size_t vvvo_size = checked_mul(vvv, n_occ);
  const std::size_t ooov_size = checked_mul(ooo, n_vir);
  if (eps_occ.size() != n_occ || eps_vir.size() != n_vir || t1.size() != ov ||
      t2.size() != t2_size || v_ovov.size() != ovov_size || v_vvvo.size() != vvvo_size ||
      v_ooov.size() != ooov_size) {
    throw std::invalid_argument("Köhn (T)-F12 tensor shape mismatch");
  }
  const bool has_vir_coupling = (n_cabs > 0) && !f_virt_cabs.empty() && !c_tilde.empty();
  const bool has_cabs_provider = (n_cabs > 0) && static_cast<bool>(cabs_triple_provider);
  const bool has_cabs_spans = (n_cabs > 0) && !w_cabs.empty() && !v_cabs.empty();
  if (has_cabs_provider && (!w_cabs.empty() || !v_cabs.empty())) {
    throw std::invalid_argument(
        "Köhn (T)-F12 cannot combine streaming cabs_triple_provider with dense w_cabs/v_cabs "
        "spans");
  }
  const bool has_cabs_block = has_cabs_provider || has_cabs_spans;
  if (has_vir_coupling) {
    const std::size_t f_vc_size = checked_mul(checked_mul(n_occ, vv), n_cabs);
    const std::size_t c_til_size = checked_mul(checked_mul(oo, n_cabs), n_vir);
    if (f_virt_cabs.size() != f_vc_size || c_tilde.size() != c_til_size) {
      throw std::invalid_argument("Köhn (T)-F12 virtual coupling shape mismatch");
    }
  }
  const std::size_t cabs_slice_size = has_cabs_block ? checked_mul(vv, n_cabs) : 0;
  if (has_cabs_block) {
    if (eps_cabs.size() != n_cabs) {
      throw std::invalid_argument("Köhn (T)-F12 CABS orbital energy shape mismatch");
    }
    if (!has_cabs_provider) {
      const std::size_t cabs_block_size = checked_mul(ooo, cabs_slice_size);
      if (w_cabs.size() != cabs_block_size || v_cabs.size() != cabs_block_size) {
        throw std::invalid_argument("Köhn (T)-F12 CABS triples block shape mismatch");
      }
    }
  }
  const auto all_finite = [](std::span<const double> values) {
    return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
  };
  if (!all_finite(eps_occ) || !all_finite(eps_vir) || (has_cabs_block && !all_finite(eps_cabs))) {
    throw std::invalid_argument("Köhn (T)-F12 orbital energies must be finite");
  }
  constexpr double kTriplesDenomTol = 1.0e-12;

  ScopedCorrLinalgPlan guard(linalg_plan);
  KohnTf12EnergyResult out;

  // Helpers to index closed-shell tensors.
  auto t2_at = [&](std::size_t i, std::size_t j, std::size_t a, std::size_t b) -> double {
    return t2[((i * n_occ + j) * n_vir + a) * n_vir + b];
  };
  auto v_ovov_at = [&](std::size_t i, std::size_t a, std::size_t j, std::size_t b) -> double {
    return v_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
  };
  auto v_vvvo_at = [&](std::size_t a, std::size_t b, std::size_t c, std::size_t i) -> double {
    return v_vvvo[((a * n_vir + b) * n_vir + c) * n_occ + i];
  };
  auto v_ooov_at = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t a) -> double {
    return v_ooov[((i * n_occ + j) * n_occ + k) * n_vir + a];
  };

  std::vector<double> w_conv(vvv, 0.0);
  std::vector<double> w_f12(vvv, 0.0);
  std::vector<double> v_conv(vvv, 0.0);
  std::vector<double> v_tot(vvv, 0.0);

  std::vector<double> vir_arena;
  if (has_vir_coupling) {
    vir_arena.resize(cc::kohn_tf12_aot::kohn_tf12_vir_coupling_arena_elements(n_vir, n_cabs));
  }
  std::vector<double> cabs_arena;
  std::vector<double> denom_cabs;
  std::vector<double> w_cabs_slice;
  std::vector<double> v_cabs_slice;
  if (has_cabs_block) {
    cabs_arena.resize(cc::kohn_tf12_aot::kohn_tf12_cabs_energy_arena_elements(n_vir, n_cabs));
    denom_cabs.resize(cabs_slice_size);
    if (has_cabs_provider) {
      w_cabs_slice.resize(cabs_slice_size);
      v_cabs_slice.resize(cabs_slice_size);
    }
  }

  // Permutations of (i, j, k) paired with simultaneous permutations of (a, b, c).
  constexpr std::array<std::array<std::size_t, 3>, 6> kPerms{{
      {0, 1, 2},
      {0, 2, 1},
      {1, 0, 2},
      {1, 2, 0},
      {2, 0, 1},
      {2, 1, 0},
  }};

  double e_conv_acc = 0.0;
  double e_tot_vir_acc = 0.0;
  double e_cabs_acc = 0.0;

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::array<std::size_t, 3> occ_idx{i, j, k};
        std::fill(w_conv.begin(), w_conv.end(), 0.0);
        std::fill(w_f12.begin(), w_f12.end(), 0.0);

        for (const auto& perm : kPerms) {
          const std::size_t pi = occ_idx[perm[0]];
          const std::size_t pj = occ_idx[perm[1]];
          const std::size_t pk = occ_idx[perm[2]];

          // Conventional connected triples source for this permutation:
          //   W_p[a', b', c'] = sum_d (b' d | a' pi) T[pj, pk, c', d]
          //                   - sum_l (l pj | pi pk) T[l, pk? -> T[pi, l, a', b']?
          // Standard closed-shell RCCSD(T) (Lee-Rendell-Taylor / PySCF ccsd_t):
          //   W_ijk^{abc} = P^{abc}_{ijk} [ sum_d (bd|ai) T_{jk}^{cd} - sum_l (lj|ik) T_{lc}^{ab} ]
          // Note: (lj|ik) in chemist notation = v_ooov? Wait: v_ooov[l, j, i, c] = (lj|ic)!
          // Exact PySCF ccsd_t formula:
          //   W_{ijk}^{abc} = P_{ijk}^{abc} ( sum_d (bd|ai) t2_{jk}^{dc} - sum_l (lj|kc)
          //   t2_{il}^{ab} )
          // Wait: check indices of the second term!
          // (ck|lj) = (lj|kc) = v_ooov[l, j, k, c]! Contracted with t2[i, l, a, b]!
          // And first term: (bd|ai) = v_vvvo[b, d, a, i] contracted with t2[j, k, d, c]!
          // Let's verify index symmetry: P swaps (i,a), (j,b), (k,c) together!
          for (std::size_t ap = 0; ap < n_vir; ++ap) {
            for (std::size_t bp = 0; bp < n_vir; ++bp) {
              for (std::size_t cp = 0; cp < n_vir; ++cp) {
                double val = 0.0;
                for (std::size_t d = 0; d < n_vir; ++d) {
                  val += v_vvvo_at(bp, d, ap, pi) * t2_at(pj, pk, d, cp);
                }
                for (std::size_t l = 0; l < n_occ; ++l) {
                  val -= v_ooov_at(l, pj, pk, cp) * t2_at(pi, l, ap, bp);
                }
                std::array<std::size_t, 3> dst{};
                dst[perm[0]] = ap;
                dst[perm[1]] = bp;
                dst[perm[2]] = cp;
                w_conv[(dst[0] * n_vir + dst[1]) * n_vir + dst[2]] += val;
              }
            }
          }

          if (has_vir_coupling) {
            // Invoke build-time AOT kernel `kohn_tf12_vir_coupling`: abx,xc->abc!
            const double* f_pi = f_virt_cabs.data() + pi * vv * n_cabs;
            const double* c_pjpk = c_tilde.data() + (pj * n_occ + pk) * n_cabs * n_vir;
            cc::kohn_tf12_aot::kohn_tf12_vir_coupling_Inputs inp{};
            inp.c_tilde = c_pjpk;
            inp.f_virt_cabs = f_pi;
            const auto res = cc::kohn_tf12_aot::run_kohn_tf12_vir_coupling_cpu(
                n_vir, n_cabs, inp, vir_arena.data(), vir_arena.size(), dispatch_corr_gemm);
            out.contraction_work +=
                cc::kohn_tf12_aot::kohn_tf12_vir_coupling_contraction_work(n_vir, n_cabs);
            for (std::size_t ap = 0; ap < n_vir; ++ap) {
              for (std::size_t bp = 0; bp < n_vir; ++bp) {
                for (std::size_t cp = 0; cp < n_vir; ++cp) {
                  std::array<std::size_t, 3> dst{};
                  dst[perm[0]] = ap;
                  dst[perm[1]] = bp;
                  dst[perm[2]] = cp;
                  w_f12[(dst[0] * n_vir + dst[1]) * n_vir + dst[2]] +=
                      res.delta_w[(ap * n_vir + bp) * n_vir + cp];
                }
              }
            }
          }
        }

        // Disconnected singles term: V_{ijk}^{abc} = W_{ijk}^{abc} + (ia|jb) t_k^c + (ia|kc) t_j^b
        // + (jb|kc) t_i^a.
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            for (std::size_t c = 0; c < n_vir; ++c) {
              const std::size_t idx = (a * n_vir + b) * n_vir + c;
              const double disc = v_ovov_at(i, a, j, b) * t1[k * n_vir + c] +
                                  v_ovov_at(i, a, k, c) * t1[j * n_vir + b] +
                                  v_ovov_at(j, b, k, c) * t1[i * n_vir + a];
              v_conv[idx] = w_conv[idx] + disc;
              v_tot[idx] = w_conv[idx] + w_f12[idx] + disc;
            }
          }
        }

        // Closed-shell singlet (T) energy contraction (Lee-Rendell-Taylor / PySCF exact):
        //   E = 1/3 sum_{ijk,abc} (4 W_{abc} + W_{bca} + W_{cab}) * (V_{abc} - V_{cba}) /
        //   D_{ijk}^{abc}
        const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            for (std::size_t c = 0; c < n_vir; ++c) {
              const double denom = e_ijk - eps_vir[a] - eps_vir[b] - eps_vir[c];
              if (!std::isfinite(denom) || std::abs(denom) <= kTriplesDenomTol) {
                throw std::invalid_argument(
                    "singular or non-finite virtual triples energy denominator in Köhn (T)-F12");
              }
              const std::size_t abc = (a * n_vir + b) * n_vir + c;
              const std::size_t bca = (b * n_vir + c) * n_vir + a;
              const std::size_t cab = (c * n_vir + a) * n_vir + b;
              const std::size_t cba = (c * n_vir + b) * n_vir + a;

              const double z_conv = 4.0 * w_conv[abc] + w_conv[bca] + w_conv[cab];
              e_conv_acc += (1.0 / 3.0) * z_conv * (v_conv[abc] - v_conv[cba]) / denom;

              const double wt_abc = w_conv[abc] + w_f12[abc];
              const double wt_bca = w_conv[bca] + w_f12[bca];
              const double wt_cab = w_conv[cab] + w_f12[cab];
              const double z_tot = 4.0 * wt_abc + wt_bca + wt_cab;
              e_tot_vir_acc += (1.0 / 3.0) * z_tot * (v_tot[abc] - v_tot[cba]) / denom;
            }
          }
        }

        if (has_cabs_block) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t x = 0; x < n_cabs; ++x) {
                const double d_cabs = e_ijk - eps_vir[a] - eps_vir[b] - eps_cabs[x];
                if (!std::isfinite(d_cabs) || std::abs(d_cabs) <= kTriplesDenomTol) {
                  throw std::invalid_argument(
                      "singular or non-finite CABS triples energy denominator in Köhn (T)-F12");
                }
                denom_cabs[(a * n_vir + b) * n_cabs + x] = d_cabs;
              }
            }
          }
          cc::kohn_tf12_aot::kohn_tf12_cabs_energy_Inputs cinp{};
          cinp.denom_cabs = denom_cabs.data();
          if (has_cabs_provider) {
            cabs_triple_provider(i, j, k, w_cabs_slice, v_cabs_slice);
            cinp.w_cabs = w_cabs_slice.data();
            cinp.v_cabs = v_cabs_slice.data();
          } else {
            const std::size_t triple_off = ((i * n_occ + j) * n_occ + k) * cabs_slice_size;
            cinp.v_cabs = v_cabs.data() + triple_off;
            cinp.w_cabs = w_cabs.data() + triple_off;
          }
          const auto cres = cc::kohn_tf12_aot::run_kohn_tf12_cabs_energy_cpu(
              n_vir, n_cabs, cinp, cabs_arena.data(), cabs_arena.size(), dispatch_corr_gemm);
          e_cabs_acc += *cres.energy;
          out.contraction_work +=
              cc::kohn_tf12_aot::kohn_tf12_cabs_energy_contraction_work(n_vir, n_cabs);
        }
      }
    }
  }

  out.conventional_triples_energy = e_conv_acc;
  out.f12_virtual_coupling_energy = e_tot_vir_acc - e_conv_acc;
  out.f12_cabs_triples_energy = e_cabs_acc;
  out.total_tf12_energy = e_tot_vir_acc + e_cabs_acc;
  if (has_vir_coupling && has_cabs_block) {
    out.truncation_name = "truncated_vir_and_1cabs_coupling";
  } else if (has_vir_coupling) {
    out.truncation_name = "truncated_vir_coupling_only";
  } else if (has_cabs_block) {
    out.truncation_name = "truncated_1cabs_only";
  } else {
    out.truncation_name = "conventional_t_zero_f12";
  }
  return out;
}

}  // namespace generativeqc::f12
