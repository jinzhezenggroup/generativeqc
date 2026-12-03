#include "posthf/f12_molecular.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_cabs_singles_cpu.hpp"
#include "f12/generated_f12_mp2_molecular_pair_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/f12_runtime.hpp"

namespace generativeqc::f12 {
namespace {

thread_local const tensor::CpuLinalgPlan* g_mol_linalg_plan = nullptr;

class ScopedMolLinalgPlan {
 public:
  explicit ScopedMolLinalgPlan(const tensor::CpuLinalgPlan& plan) noexcept
      : previous_(g_mol_linalg_plan) {
    g_mol_linalg_plan = &plan;
  }
  ~ScopedMolLinalgPlan() noexcept { g_mol_linalg_plan = previous_; }
  ScopedMolLinalgPlan(const ScopedMolLinalgPlan&) = delete;
  ScopedMolLinalgPlan& operator=(const ScopedMolLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
};

void dispatch_mol_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                       double alpha, const double* a, std::size_t lda, const double* b,
                       std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_mol_linalg_plan != nullptr ? *g_mol_linalg_plan : default_plan;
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

void validate_matching_atoms(const core::System& a, const core::System& b, const char* label) {
  if (a.atoms.size() != b.atoms.size() || a.atoms.empty()) {
    throw std::invalid_argument(std::string(label) + " atom count mismatch or empty molecule");
  }
  for (std::size_t i = 0; i < a.atoms.size(); ++i) {
    if (a.atoms[i].atomic_number != b.atoms[i].atomic_number ||
        a.atoms[i].ecp_core != b.atoms[i].ecp_core) {
      throw std::invalid_argument(std::string(label) + " atomic species mismatch");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (std::abs(a.atoms[i].position[axis] - b.atoms[i].position[axis]) > 1e-12) {
        throw std::invalid_argument(std::string(label) + " geometry mismatch");
      }
    }
  }
}

bool solve_linear_system_pivoted(std::vector<double> a, std::vector<double>& b, std::size_t n) {
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double candidate = std::abs(a[row * n + col]);
      if (candidate > best) {
        best = candidate;
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < 1e-14) {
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

struct DfRhfResult {
  double total_energy{0.0};
  std::size_t n_occ{0};
  std::size_t n_mo{0};
  std::size_t iterations{0};
  std::vector<double> mo_coefficients;  // [n_obs, n_mo], row-major
  std::vector<double> orbital_energies;
};

DfRhfResult run_closed_shell_df_rhf(const core::System& obs_system,
                                    const core::System& df_aux_system,
                                    const MolecularDfMp2F12Options& options) {
  if (obs_system.multiplicity != 1) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                              "DF-MP2-F12 currently requires closed-shell multiplicity=1");
  }
  if (!obs_system.ecp_terms.empty()) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                              "DF-MP2-F12 does not yet admit ECP terms");
  }
  int ionic_sum = 0;
  for (const auto& atom : obs_system.atoms) {
    ionic_sum += atom.ionic_charge();
  }
  const int n_electrons =
      obs_system.electron_count > 0 ? obs_system.electron_count : (ionic_sum - obs_system.charge);
  if (n_electrons <= 0 || (n_electrons % 2) != 0) {
    throw std::invalid_argument("closed-shell DF-MP2-F12 requires a positive even electron count");
  }
  const std::size_t n_occ = static_cast<std::size_t>(n_electrons / 2);

  const auto one_e = integrals::build_integrals(obs_system, false, false);
  const auto df = integrals::build_density_fitting_integrals(obs_system, df_aux_system, false, 0.0);
  const std::size_t nbf = one_e.nbf;
  const std::size_t naux = df.naux;
  const auto metric_factor =
      integrals::factor_density_fitting_metric(df.metric, naux, options.metric_relative_threshold);

  // Build canonical orthogonalizer X = U_S * s^{-1/2} for OBS.
  const auto s_eig = tensor::cpu_symmetric_eigen(one_e.overlap, nbf, options.linalg_plan);
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] > 1.0e-10) {
      kept.push_back(k);
    }
  }
  const std::size_t n_mo = kept.size();
  if (n_mo <= n_occ) {
    throw std::invalid_argument(
        "OBS has insufficient linearly independent orbitals for virtual space");
  }
  std::vector<double> ortho(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  // Form whitened three-center tensor B[P, mu, nu] = sum_Q W[P, Q] * (mu nu | Q).
  const std::size_t nbf_sq = nbf * nbf;
  std::vector<double> b_tensor(naux * nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, metric_factor.inverse_square_root.data(),
                   df.three_center.data(), b_tensor.data(), 1.0, 0.0, options.linalg_plan);

  auto diagonalize_fock = [&](const std::vector<double>& fock, std::vector<double>& c_mo,
                              std::vector<double>& eps) {
    std::vector<double> tmp(nbf * n_mo, 0.0);
    std::vector<double> f_ortho(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, fock.data(), ortho.data(), tmp.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), f_ortho.data(), 1.0, 0.0,
                     options.linalg_plan);
    for (std::size_t i = 0; i < n_mo; ++i) {
      for (std::size_t j = i + 1; j < n_mo; ++j) {
        const double sym = 0.5 * (f_ortho[i * n_mo + j] + f_ortho[j * n_mo + i]);
        f_ortho[i * n_mo + j] = sym;
        f_ortho[j * n_mo + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(f_ortho), n_mo, options.linalg_plan);
    eps = eig.values;
    c_mo.assign(nbf * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c_mo.data(), 1.0,
                     0.0, options.linalg_plan);
  };

  std::vector<double> c_mo;
  std::vector<double> eps;
  diagonalize_fock(one_e.hcore, c_mo, eps);

  auto build_density = [&](const std::vector<double>& c, std::vector<double>& c_occ,
                           std::vector<double>& d) {
    c_occ.assign(nbf * n_occ, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        c_occ[mu * n_occ + i] = c[mu * n_mo + i];
      }
    }
    d.assign(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     options.linalg_plan);
  };

  std::vector<double> c_occ;
  std::vector<double> density;
  build_density(c_mo, c_occ, density);

  constexpr std::size_t kMaxDiis = 8;
  std::vector<std::vector<double>> diis_focks;
  std::vector<std::vector<double>> diis_errors;

  std::vector<double> aux_vec(naux, 0.0);
  std::vector<double> coulomb(nbf_sq, 0.0);
  std::vector<double> exchange(nbf_sq, 0.0);
  std::vector<double> half_k(nbf * n_occ, 0.0);
  std::vector<double> fock(nbf_sq, 0.0);
  std::vector<double> tmp_fd(nbf_sq, 0.0);
  std::vector<double> fds(nbf_sq, 0.0);
  std::vector<double> comm(nbf_sq, 0.0);
  std::vector<double> comm_x(nbf * n_mo, 0.0);
  std::vector<double> err_mo(n_mo * n_mo, 0.0);

  double prev_energy = std::numeric_limits<double>::quiet_NaN();
  bool converged = false;
  std::size_t iter_done = 0;

  for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
    // J[mu, nu] = sum_P B[P, mu, nu] * (2 * sum_{rs} B[P, r, s] D[r, s]).
    tensor::cpu_gemv('N', naux, nbf_sq, b_tensor.data(), density.data(), aux_vec.data(), 2.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_tensor.data(), aux_vec.data(), coulomb.data(), 1.0, 0.0,
                     options.linalg_plan);

    // K[mu, nu] = sum_P (B_P * C_occ) * (B_P * C_occ)^T.
    std::fill(exchange.begin(), exchange.end(), 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_tensor.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, bp, c_occ.data(), half_k.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, half_k.data(), half_k.data(), exchange.data(),
                       1.0, 1.0, options.linalg_plan);
    }

    double elec_energy = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fock[k] = one_e.hcore[k] + coulomb[k] - exchange[k];
      elec_energy += density[k] * (one_e.hcore[k] + fock[k]);
    }
    const double total_energy = one_e.nuclear_repulsion + elec_energy;

    // Orbital gradient commutator e = X^T (F D S - S D F) X.
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fock.data(), density.data(), tmp_fd.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp_fd.data(), one_e.overlap.data(), fds.data(), 1.0,
                     0.0, options.linalg_plan);
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t j = 0; j < nbf; ++j) {
        comm[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, comm.data(), ortho.data(), comm_x.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), comm_x.data(), err_mo.data(), 1.0,
                     0.0, options.linalg_plan);

    double max_grad = 0.0;
    for (double v : err_mo) {
      max_grad = std::max(max_grad, std::abs(v));
    }

    // Pulay DIIS extrapolation.
    if (diis_focks.size() == kMaxDiis) {
      diis_focks.erase(diis_focks.begin());
      diis_errors.erase(diis_errors.begin());
    }
    diis_focks.push_back(fock);
    diis_errors.push_back(err_mo);

    std::vector<double> fock_extrap = fock;
    if (diis_focks.size() >= 2) {
      const std::size_t m = diis_focks.size();
      const std::size_t dim = m + 1;
      std::vector<double> bmat(dim * dim, 0.0);
      std::vector<double> rhs(dim, 0.0);
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = i; j < m; ++j) {
          double dot = 0.0;
          for (std::size_t k = 0; k < err_mo.size(); ++k) {
            dot += diis_errors[i][k] * diis_errors[j][k];
          }
          bmat[i * dim + j] = dot;
          bmat[j * dim + i] = dot;
        }
        bmat[i * dim + m] = -1.0;
        bmat[m * dim + i] = -1.0;
      }
      rhs[m] = -1.0;
      if (solve_linear_system_pivoted(bmat, rhs, dim)) {
        std::fill(fock_extrap.begin(), fock_extrap.end(), 0.0);
        for (std::size_t i = 0; i < m; ++i) {
          const double w = rhs[i];
          for (std::size_t k = 0; k < nbf_sq; ++k) {
            fock_extrap[k] += w * diis_focks[i][k];
          }
        }
      }
    }

    const std::vector<double> prev_density = density;
    diagonalize_fock(fock_extrap, c_mo, eps);
    build_density(c_mo, c_occ, density);

    double diff_sq = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      const double d = density[k] - prev_density[k];
      diff_sq += d * d;
    }
    const double density_rms = std::sqrt(diff_sq / static_cast<double>(nbf_sq));
    const double delta_e = std::isfinite(prev_energy) ? std::abs(total_energy - prev_energy) : 1.0;
    prev_energy = total_energy;
    iter_done = iter;

    if (iter > 1 && delta_e < options.scf_energy_tolerance &&
        density_rms < options.scf_density_tolerance && max_grad < 1.0e-8) {
      // Final canonical diagonalization of the un-extrapolated physical Fock matrix.
      diagonalize_fock(fock, c_mo, eps);
      converged = true;
      break;
    }
  }

  if (!converged) {
    throw std::runtime_error("closed-shell DF-RHF failed to converge within scf_max_iterations");
  }

  DfRhfResult out;
  out.total_energy = prev_energy;
  out.n_occ = n_occ;
  out.n_mo = n_mo;
  out.iterations = iter_done;
  out.mo_coefficients = std::move(c_mo);
  out.orbital_energies = std::move(eps);
  return out;
}

// Transform AO three-center tensor `(n_ao, n_ao, n_aux)` into occupied-left MO
// blocks `by_occ[i]` of shape `(n_aux, n_ri)` for each occupied orbital `i`.
std::vector<std::vector<double>> transform_occ_ri_three_center(
    const std::vector<double>& ao_three_center, std::size_t n_ao, std::size_t n_aux,
    const std::vector<double>& c_occ_ri, const std::vector<double>& c_ri, std::size_t n_occ,
    std::size_t n_ri, const tensor::CpuLinalgPlan& plan) {
  std::vector<std::vector<double>> by_occ(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
  std::vector<double> ao_slice(n_ao * n_ao, 0.0);
  std::vector<double> half(n_occ * n_ao, 0.0);
  std::vector<double> mo_slice(n_occ * n_ri, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_ao; ++nu) {
        ao_slice[mu * n_ao + nu] = ao_three_center[(mu * n_ao + nu) * n_aux + p];
      }
    }
    tensor::cpu_gemm('T', 'N', n_occ, n_ao, n_ao, c_occ_ri.data(), ao_slice.data(), half.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_occ, n_ri, n_ao, half.data(), c_ri.data(), mo_slice.data(), 1.0,
                     0.0, plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      std::copy_n(mo_slice.data() + i * n_ri, n_ri, by_occ[i].data() + p * n_ri);
    }
  }
  return by_occ;
}

}  // namespace

PreparedMolecularF12State prepare_molecular_df_mp2_f12(const core::System& obs_system,
                                                       const core::System& cabs_system,
                                                       const core::System& df_aux_system,
                                                       const MolecularDfMp2F12Options& options) {
  validate_matching_atoms(obs_system, cabs_system, "CABS");
  validate_matching_atoms(obs_system, df_aux_system, "DF auxiliary");
  if (obs_system.basis_representation != cabs_system.basis_representation) {
    throw std::invalid_argument(
        "OBS and CABS systems must share Cartesian/spherical representation");
  }
  if (!std::isfinite(options.slater_beta) || options.slater_beta <= 0.0) {
    throw std::invalid_argument("slater_beta must be finite and positive");
  }
  if (!std::isfinite(options.metric_relative_threshold) ||
      options.metric_relative_threshold < 0.0) {
    throw std::invalid_argument("metric_relative_threshold must be finite and non-negative");
  }
  if (!std::isfinite(options.cabs_eigenvalue_threshold) ||
      options.cabs_eigenvalue_threshold < 0.0) {
    throw std::invalid_argument("cabs_eigenvalue_threshold must be finite and non-negative");
  }

  // 1. Run closed-shell DF-RHF on OBS + DF auxiliary basis.
  const DfRhfResult rhf = run_closed_shell_df_rhf(obs_system, df_aux_system, options);
  const std::size_t n_occ = rhf.n_occ;
  const std::size_t n_mo_obs = rhf.n_mo;
  const std::size_t n_vir = n_mo_obs - n_occ;

  // 2. Construct combined OBS + CABS system and orthonormal CABS+ RI frame.
  core::System ri_system = obs_system;
  ri_system.shells.insert(ri_system.shells.end(), cabs_system.shells.begin(),
                          cabs_system.shells.end());
  const auto ri_one_e = integrals::build_integrals(ri_system, false, false);
  const auto obs_one_e = integrals::build_integrals(obs_system, false, false);
  const std::size_t n_obs_ao = obs_one_e.nbf;
  const std::size_t n_ri_ao = ri_one_e.nbf;
  const std::size_t n_cabs_ao = n_ri_ao - n_obs_ao;
  if (n_cabs_ao == 0) {
    throw std::invalid_argument("CABS system must provide at least one basis function");
  }

  // Extract S_ox [n_obs_ao, n_cabs_ao] and S_xx [n_cabs_ao, n_cabs_ao].
  std::vector<double> s_ox(n_obs_ao * n_cabs_ao, 0.0);
  std::vector<double> s_xx(n_cabs_ao * n_cabs_ao, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
      s_ox[mu * n_cabs_ao + nu] = ri_one_e.overlap[mu * n_ri_ao + (n_obs_ao + nu)];
    }
  }
  for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
    for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
      s_xx[mu * n_cabs_ao + nu] = ri_one_e.overlap[(n_obs_ao + mu) * n_ri_ao + (n_obs_ao + nu)];
    }
  }

  // Project out OBS span from CABS: M = C_OBS^T S_ox, S_perp = S_xx - M^T M.
  std::vector<double> m_proj(n_mo_obs * n_cabs_ao, 0.0);
  tensor::cpu_gemm('T', 'N', n_mo_obs, n_cabs_ao, n_obs_ao, rhf.mo_coefficients.data(), s_ox.data(),
                   m_proj.data(), 1.0, 0.0, options.linalg_plan);
  std::vector<double> s_perp = s_xx;
  tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs_ao, n_mo_obs, m_proj.data(), m_proj.data(),
                   s_perp.data(), -1.0, 1.0, options.linalg_plan);
  for (std::size_t i = 0; i < n_cabs_ao; ++i) {
    for (std::size_t j = i + 1; j < n_cabs_ao; ++j) {
      const double sym = 0.5 * (s_perp[i * n_cabs_ao + j] + s_perp[j * n_cabs_ao + i]);
      s_perp[i * n_cabs_ao + j] = sym;
      s_perp[j * n_cabs_ao + i] = sym;
    }
  }

  const auto cabs_eig =
      tensor::cpu_symmetric_eigen(std::move(s_perp), n_cabs_ao, options.linalg_plan);
  std::vector<std::size_t> kept_cabs;
  for (std::size_t k = 0; k < n_cabs_ao; ++k) {
    if (cabs_eig.values[k] > options.cabs_eigenvalue_threshold) {
      kept_cabs.push_back(k);
    }
  }
  const std::size_t n_cabs = kept_cabs.size();
  if (n_cabs == 0) {
    throw std::runtime_error("no linearly independent CABS functions survived threshold");
  }
  const std::size_t n_ri = n_mo_obs + n_cabs;

  // V [n_cabs_ao, n_cabs] = U_kept * Lambda_kept^{-1/2}, and top block = -C_OBS * M * V.
  std::vector<double> v_cabs(n_cabs_ao * n_cabs, 0.0);
  for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
    for (std::size_t col = 0; col < n_cabs; ++col) {
      const std::size_t k = kept_cabs[col];
      v_cabs[mu * n_cabs + col] =
          cabs_eig.vectors[mu * n_cabs_ao + k] / std::sqrt(cabs_eig.values[k]);
    }
  }
  std::vector<double> mv(n_mo_obs * n_cabs, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo_obs, n_cabs, n_cabs_ao, m_proj.data(), v_cabs.data(), mv.data(),
                   1.0, 0.0, options.linalg_plan);
  std::vector<double> c_cabs_top(n_obs_ao * n_cabs, 0.0);
  tensor::cpu_gemm('N', 'N', n_obs_ao, n_cabs, n_mo_obs, rhf.mo_coefficients.data(), mv.data(),
                   c_cabs_top.data(), -1.0, 0.0, options.linalg_plan);

  // Assemble full orthonormal C_RI [n_ri_ao, n_ri] = [ C_OBS, -C_OBS*M*V ; 0, V ].
  std::vector<double> c_ri(n_ri_ao * n_ri, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      c_ri[mu * n_ri + p] = rhf.mo_coefficients[mu * n_mo_obs + p];
    }
    for (std::size_t c = 0; c < n_cabs; ++c) {
      c_ri[mu * n_ri + (n_mo_obs + c)] = c_cabs_top[mu * n_cabs + c];
    }
  }
  for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
    for (std::size_t c = 0; c < n_cabs; ++c) {
      c_ri[(n_obs_ao + mu) * n_ri + (n_mo_obs + c)] = v_cabs[mu * n_cabs + c];
    }
  }
  std::vector<double> c_occ_ri(n_ri_ao * n_occ, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ_ri[mu * n_occ + i] = c_ri[mu * n_ri + i];
    }
  }

  // Transform H_core into the extended RI MO basis: H_RI = C_RI^T H_AO C_RI.
  std::vector<double> h_tmp(n_ri_ao * n_ri, 0.0);
  std::vector<double> hcore_ri(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ri_one_e.hcore.data(), c_ri.data(),
                   h_tmp.data(), 1.0, 0.0, options.linalg_plan);
  tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, c_ri.data(), h_tmp.data(), hcore_ri.data(), 1.0,
                   0.0, options.linalg_plan);

  // 3. Evaluate Coulomb and all 4 F12 geminal DF integrals in extended RI space.
  const auto df_coul =
      integrals::build_density_fitting_integrals(ri_system, df_aux_system, false, 0.0);
  const std::size_t n_aux = df_coul.naux;
  const auto coul_metric = integrals::factor_density_fitting_metric(
      df_coul.metric, n_aux, options.metric_relative_threshold);

  // J^{-1} = W^T W [n_aux, n_aux].
  std::vector<double> j_inv(n_aux * n_aux, 0.0);
  tensor::cpu_gemm('T', 'N', n_aux, n_aux, n_aux, coul_metric.inverse_square_root.data(),
                   coul_metric.inverse_square_root.data(), j_inv.data(), 1.0, 0.0,
                   options.linalg_plan);

  // Full Coulomb raw_coulomb_all [n_aux, n_ri, n_ri].
  std::vector<double> raw_coulomb_all(n_aux * n_ri * n_ri, 0.0);
  std::vector<double> ao_slice(n_ri_ao * n_ri_ao, 0.0);
  std::vector<double> half_all(n_ri_ao * n_ri, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
        ao_slice[mu * n_ri_ao + nu] = df_coul.three_center[(mu * n_ri_ao + nu) * n_aux + p];
      }
    }
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), c_ri.data(),
                     half_all.data(), 1.0, 0.0, options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, c_ri.data(), half_all.data(),
                     raw_coulomb_all.data() + p * n_ri * n_ri, 1.0, 0.0, options.linalg_plan);
  }

  // Extract raw_coulomb_occ [n_aux, n_occ, n_ri] and solve fit_occ = J^{-1} * raw_coulomb_occ.
  std::vector<double> raw_coulomb_occ(n_aux * n_occ * n_ri, 0.0);
  std::vector<std::vector<double>> raw_coulomb_by_occ(n_occ,
                                                      std::vector<double>(n_aux * n_ri, 0.0));
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double* src = raw_coulomb_all.data() + (p * n_ri + i) * n_ri;
      std::copy_n(src, n_ri, raw_coulomb_occ.data() + (p * n_occ + i) * n_ri);
      std::copy_n(src, n_ri, raw_coulomb_by_occ[i].data() + p * n_ri);
    }
  }
  std::vector<double> fit_occ(n_aux * n_occ * n_ri, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_occ * n_ri, n_aux, j_inv.data(), raw_coulomb_occ.data(),
                   fit_occ.data(), 1.0, 0.0, options.linalg_plan);
  std::vector<std::vector<double>> fit_by_occ(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      std::copy_n(fit_occ.data() + (p * n_occ + i) * n_ri, n_ri, fit_by_occ[i].data() + p * n_ri);
    }
  }

  // Prepare six-Gaussian Slater geminal f(r) = -exp(-beta*r)/beta (Kato cusp slope +1).
  integrals::FittedSlater slater{};
  if (!integrals::make_fitted_slater(
          options.slater_beta, integrals::SlaterFitNormalization::negative_exponential_over_beta,
          slater)) {
    throw std::invalid_argument("failed to construct six-Gaussian Slater geminal fit");
  }

  PreparedMolecularF12State state;
  state.hf_energy = rhf.total_energy;
  state.n_occ = n_occ;
  state.n_vir = n_vir;
  state.n_cabs = n_cabs;
  state.n_ri = n_ri;
  state.n_aux = n_aux;
  state.scf_iterations = rhf.iterations;
  state.hcore_ri = std::move(hcore_ri);
  state.raw_coulomb_all = std::move(raw_coulomb_all);
  state.fit_occ = std::move(fit_occ);
  state.fit_by_occ = std::move(fit_by_occ);
  state.raw_coulomb_by_occ = std::move(raw_coulomb_by_occ);

  // Build and MO-transform each geminal operator in its own scope so dense AO
  // three-center tensors are released before allocating the next operator.
  auto build_and_transform_geminal = [&](integrals::GeminalProduct op,
                                         std::vector<std::vector<double>>& raw_by_occ_out,
                                         std::vector<double>& metric_out) {
    auto df_op = integrals::build_f12_density_fitting_integrals(ri_system, df_aux_system, op,
                                                                slater, slater, false);
    raw_by_occ_out = transform_occ_ri_three_center(df_op.three_center, n_ri_ao, n_aux, c_occ_ri,
                                                   c_ri, n_occ, n_ri, options.linalg_plan);
    metric_out = std::move(df_op.metric);
  };
  build_and_transform_geminal(integrals::GeminalProduct::factor, state.raw_f12_by_occ,
                              state.metric_f12);
  build_and_transform_geminal(integrals::GeminalProduct::product, state.raw_f12_squared_by_occ,
                              state.metric_f12_squared);
  build_and_transform_geminal(integrals::GeminalProduct::factor_over_distance,
                              state.raw_f12_over_coulomb_by_occ, state.metric_f12_over_coulomb);
  build_and_transform_geminal(integrals::GeminalProduct::gradient_product,
                              state.raw_double_commutator_by_occ, state.metric_double_commutator);
  return state;
}

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cpu(const core::System& obs_system,
                                                         const core::System& cabs_system,
                                                         const core::System& df_aux_system,
                                                         const MolecularDfMp2F12Options& options) {
  const auto state = prepare_molecular_df_mp2_f12(obs_system, cabs_system, df_aux_system, options);
  const std::size_t n_occ = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;

  ScopedMolLinalgPlan scoped_plan(options.linalg_plan);

  // 1. Extended DF Fock and exchange in RI space via build-time AOT kernel.
  namespace cabs_aot = generativeqc::f12::cabs_generated;
  std::vector<double> fock_arena(cabs_aot::extended_df_fock_arena_elements(n_occ, n_ext, n_aux),
                                 0.0);
  cabs_aot::extended_df_fock_Inputs fock_in{};
  fock_in.fit = state.fit_occ.data();
  fock_in.hcore = state.hcore_ri.data();
  fock_in.raw_coulomb_all = state.raw_coulomb_all.data();
  const auto fock_out = cabs_aot::run_extended_df_fock_cpu(
      n_occ, n_ext, n_aux, fock_in, fock_arena.data(), fock_arena.size(), &dispatch_mol_gemm);
  const std::vector<double> fock_ri(fock_out.fock, fock_out.fock + n_ri * n_ri);
  const std::vector<double> exchange_ri(fock_out.exchange, fock_out.exchange + n_ri * n_ri);

  std::size_t total_work = cabs_aot::extended_df_fock_contraction_work(n_occ, n_ext, n_aux);

  // 2. Solve CABS singles correction (#3199).
  const auto cabs = solve_cabs_singles_cpu(n_occ, n_ri, fock_ri, false, options.linalg_plan);
  total_work += cabs.contraction_work;
  double cabs_max_res = 0.0;
  for (double r : cabs.residual) {
    cabs_max_res = std::max(cabs_max_res, std::abs(r));
  }

  // 3. Evaluate all i <= j MP2-F12/3C(FIX) and ordinary DF-MP2 pair energies (#3200).
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  const std::size_t diag_arena = pair_aot::mp2_f12_diag_arena_elements(n_occ, n_vir, n_cabs, n_aux);
  const std::size_t offdiag_arena =
      (n_occ > 1) ? pair_aot::mp2_f12_offdiag_arena_elements(n_occ, n_vir, n_cabs, n_aux) : 0;
  std::vector<double> pair_arena(std::max(diag_arena, offdiag_arena), 0.0);

  double mp2_energy = 0.0;
  double f12_energy = 0.0;
  std::vector<double> select_i(n_occ, 0.0);
  std::vector<double> select_j(n_occ, 0.0);

  for (std::size_t i = 0; i < n_occ; ++i) {
    std::fill(select_i.begin(), select_i.end(), 0.0);
    select_i[i] = 1.0;

    pair_aot::mp2_f12_diag_Inputs din{};
    din.exchange = exchange_ri.data();
    din.fit_i = state.fit_by_occ[i].data();
    din.fock = fock_ri.data();
    din.metric_double_commutator = state.metric_double_commutator.data();
    din.metric_f12 = state.metric_f12.data();
    din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
    din.metric_f12_squared = state.metric_f12_squared.data();
    din.raw_coulomb_i = state.raw_coulomb_by_occ[i].data();
    din.raw_double_commutator_i = state.raw_double_commutator_by_occ[i].data();
    din.raw_f12_i = state.raw_f12_by_occ[i].data();
    din.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i].data();
    din.raw_f12_squared_i = state.raw_f12_squared_by_occ[i].data();
    din.select_i = select_i.data();

    const auto dout = pair_aot::run_mp2_f12_diag_cpu(
        n_occ, n_vir, n_cabs, n_aux, din, pair_arena.data(), pair_arena.size(), &dispatch_mol_gemm);
    f12_energy += dout.pair_energy[0];
    total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

    // Ordinary closed-shell DF-MP2 diagonal pair energy: -sum_{ab} g[a,b]^2 * inv_gap[a,b].
    for (std::size_t ab = 0; ab < n_vir * n_vir; ++ab) {
      mp2_energy -= dout.g[ab] * dout.g[ab] * dout.inverse_gap[ab];
    }

    for (std::size_t j = i + 1; j < n_occ; ++j) {
      std::fill(select_j.begin(), select_j.end(), 0.0);
      select_j[j] = 1.0;

      pair_aot::mp2_f12_offdiag_Inputs oin{};
      oin.exchange = exchange_ri.data();
      oin.fit_i = state.fit_by_occ[i].data();
      oin.fit_j = state.fit_by_occ[j].data();
      oin.fock = fock_ri.data();
      oin.metric_double_commutator = state.metric_double_commutator.data();
      oin.metric_f12 = state.metric_f12.data();
      oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
      oin.metric_f12_squared = state.metric_f12_squared.data();
      oin.raw_coulomb_j = state.raw_coulomb_by_occ[j].data();
      oin.raw_double_commutator_i = state.raw_double_commutator_by_occ[i].data();
      oin.raw_double_commutator_j = state.raw_double_commutator_by_occ[j].data();
      oin.raw_f12_i = state.raw_f12_by_occ[i].data();
      oin.raw_f12_j = state.raw_f12_by_occ[j].data();
      oin.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i].data();
      oin.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j].data();
      oin.raw_f12_squared_i = state.raw_f12_squared_by_occ[i].data();
      oin.raw_f12_squared_j = state.raw_f12_squared_by_occ[j].data();
      oin.select_i = select_i.data();
      oin.select_j = select_j.data();

      const auto oout =
          pair_aot::run_mp2_f12_offdiag_cpu(n_occ, n_vir, n_cabs, n_aux, oin, pair_arena.data(),
                                            pair_arena.size(), &dispatch_mol_gemm);
      f12_energy += oout.pair_energy[0];
      total_work += pair_aot::mp2_f12_offdiag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

      // Ordinary closed-shell DF-MP2 off-diagonal pair (counting both (i,j) and (j,i)):
      // -2 * sum_{a,b} (2*g[a,b] - g[b,a]) * g[a,b] * inv_gap[a,b].
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double gab = oout.g[a * n_vir + b];
          const double gba = oout.g[b * n_vir + a];
          const double d = oout.inverse_gap[a * n_vir + b];
          mp2_energy -= 2.0 * (2.0 * gab - gba) * gab * d;
        }
      }
    }
  }

  MolecularDfMp2F12Result result;
  result.hf_energy = state.hf_energy;
  result.cabs_singles_energy = cabs.energy;
  result.mp2_ordinary_energy = mp2_energy;
  result.f12_correction_energy = f12_energy;
  result.total_energy = result.hf_energy + result.cabs_singles_energy + result.mp2_ordinary_energy +
                        result.f12_correction_energy;
  result.n_occ = n_occ;
  result.n_vir = n_vir;
  result.n_cabs = n_cabs;
  result.n_aux = n_aux;
  result.scf_iterations = state.scf_iterations;
  result.cabs_max_residual = cabs_max_res;
  result.contraction_work = total_work;
  return result;
}

}  // namespace generativeqc::f12
