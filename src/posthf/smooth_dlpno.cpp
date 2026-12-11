#include "posthf/smooth_dlpno.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_ucc_df_ladder_cpu.hpp"
#include "f12/generated_smooth_pno_cpu.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "response/solve.hpp"

namespace generativeqc::local_cc {
namespace detail {

thread_local const tensor::CpuLinalgPlan* g_smooth_plan = nullptr;

ScopedSmoothPlan::ScopedSmoothPlan(const tensor::CpuLinalgPlan& plan) noexcept
    : previous_(g_smooth_plan) {
  g_smooth_plan = &plan;
}

ScopedSmoothPlan::~ScopedSmoothPlan() noexcept { g_smooth_plan = previous_; }

void dispatch_smooth_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda, const double* b,
                          std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan = g_smooth_plan != nullptr ? *g_smooth_plan : default_plan;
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

std::size_t shell_ao_count(int l, core::BasisRepresentation rep) {
  return rep == core::kSphericalBasis ? static_cast<std::size_t>(2 * l + 1)
                                      : static_cast<std::size_t>((l + 1) * (l + 2) / 2);
}

bool solve_linear_pivoted(std::vector<double> a, std::vector<double>& b, std::size_t n) {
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

// Symmetric-equilibrated Pulay DIIS extrapolation (maintains O(1) conditioning across 12+ orders
// of magnitude in residual norm so DIIS stays active down to 1e-13 convergence).
bool extrapolate_pulay_diis(std::vector<std::vector<double>>& vecs,
                            std::vector<std::vector<double>>& errs, std::vector<double>& out_1,
                            std::vector<double>& out_2, std::size_t n1, std::size_t n2) {
  while (vecs.size() >= 2) {
    const std::size_t m = vecs.size();
    const std::size_t dim = m + 1;
    std::vector<double> gram(m * m, 0.0);
    std::vector<double> inv_scale(m, 1.0);
    for (std::size_t p = 0; p < m; ++p) {
      for (std::size_t q = p; q < m; ++q) {
        double dot = 0.0;
        const auto& ep = errs[p];
        const auto& eq = errs[q];
        for (std::size_t k = 0; k < n1 + n2; ++k) {
          dot += ep[k] * eq[k];
        }
        gram[p * m + q] = dot;
        gram[q * m + p] = dot;
      }
      const double diag = gram[p * m + p];
      inv_scale[p] = (diag > 1.0e-300) ? (1.0 / std::sqrt(diag)) : 1.0;
    }
    double max_inv_scale = 0.0;
    for (double s : inv_scale) {
      max_inv_scale = std::max(max_inv_scale, s);
    }
    if (max_inv_scale <= 0.0) max_inv_scale = 1.0;
    std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
    for (std::size_t p = 0; p < m; ++p) {
      for (std::size_t q = 0; q < m; ++q) {
        bmat[p * dim + q] = gram[p * m + q] * inv_scale[p] * inv_scale[q];
      }
      bmat[p * dim + p] += 1.0e-13;
      const double c = -inv_scale[p] / max_inv_scale;
      bmat[p * dim + m] = c;
      bmat[m * dim + p] = c;
    }
    rhs[m] = -1.0 / max_inv_scale;
    if (solve_linear_pivoted(bmat, rhs, dim)) {
      std::fill(out_1.begin(), out_1.end(), 0.0);
      std::fill(out_2.begin(), out_2.end(), 0.0);
      for (std::size_t p = 0; p < m; ++p) {
        const double w = rhs[p] * inv_scale[p];
        for (std::size_t k = 0; k < n1; ++k) out_1[k] += w * vecs[p][k];
        for (std::size_t k = 0; k < n2; ++k) out_2[k] += w * vecs[p][n1 + k];
      }
      return true;
    }
    // Drop oldest linearly dependent vector and retry.
    vecs.erase(vecs.begin());
    errs.erase(errs.begin());
  }
  return false;
}

// Compute PM gradient max_{p>q} |4 sum_A Q^A_pq (Q^A_pp - Q^A_qq)|.
double pm_gradient_max(const std::vector<double>& q_ops, std::size_t n_atoms, std::size_t n_occ) {
  const std::size_t oo = n_occ * n_occ;
  double gmax = 0.0;
  for (std::size_t p = 0; p < n_occ; ++p) {
    for (std::size_t q = 0; q < p; ++q) {
      double g = 0.0;
      for (std::size_t a = 0; a < n_atoms; ++a) {
        const double* qa = q_ops.data() + a * oo;
        g += qa[p * n_occ + q] * (qa[p * n_occ + p] - qa[q * n_occ + q]);
      }
      gmax = std::max(gmax, std::abs(4.0 * g));
    }
  }
  return gmax;
}

// Closed-shell DF-RHF reference with cached symmetric metric eigendecomposition for Daleckii-Krein.
SmoothDfRhfRef run_df_rhf_ref(const core::System& obs_system, const core::System& aux_system,
                              bool include_derivatives, const SmoothPnoCcsdOptions& opts,
                              bool build_canonical_b_mo) {
  if (obs_system.multiplicity != 1) {
    throw std::invalid_argument("SmoothPnoCcsd currently requires closed-shell multiplicity=1");
  }
  int ionic_sum = 0;
  for (const auto& atom : obs_system.atoms) {
    ionic_sum += atom.ionic_charge();
  }
  const int n_elec =
      obs_system.electron_count > 0 ? obs_system.electron_count : (ionic_sum - obs_system.charge);
  if (n_elec <= 0 || (n_elec % 2) != 0) {
    throw std::invalid_argument("SmoothPnoCcsd requires a positive even electron count");
  }
  const std::size_t n_occ = static_cast<std::size_t>(n_elec / 2);
  const auto& plan = opts.linalg_plan;

  auto one_e = integrals::build_integrals(obs_system, include_derivatives, false);
  auto df =
      integrals::build_density_fitting_integrals(obs_system, aux_system, include_derivatives, 0.0);
  const std::size_t nbf = one_e.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t naux = df.naux;
  if (include_derivatives) {
    // Use identical value-path DF metric and 3-center tensors so E+F and E-only DF-RHF energies
    // and densities are bit-identical without derivative-vs-value floating-point summation drift.
    auto df_vals = integrals::build_density_fitting_integrals(obs_system, aux_system, false, 0.0);
    df.metric = std::move(df_vals.metric);
    df.three_center = std::move(df_vals.three_center);
  }

  // Symmetric spectral J^{-1/2} and J^{-1} for exact Daleckii-Krein metric differentiation.
  std::vector<double> j_sym = df.metric;
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = p + 1; q < naux; ++q) {
      const double s = 0.5 * (j_sym[p * naux + q] + j_sym[q * naux + p]);
      j_sym[p * naux + q] = s;
      j_sym[q * naux + p] = s;
    }
  }
  auto j_eig = tensor::cpu_symmetric_eigen(std::move(j_sym), naux, plan);
  const double j_max = j_eig.values.empty() ? 0.0 : j_eig.values.back();
  const double j_cut = std::max(1.0e-14, opts.metric_relative_threshold * j_max);
  std::vector<std::size_t> j_kept;
  for (std::size_t k = 0; k < naux; ++k) {
    if (j_eig.values[k] > j_cut) {
      j_kept.push_back(k);
    }
  }
  if (j_kept.empty()) {
    throw std::runtime_error("DF Coulomb metric has no eigenvalues above threshold");
  }
  std::vector<double> w_metric(naux * naux, 0.0);
  std::vector<double> j_inv(naux * naux, 0.0);
  for (std::size_t k : j_kept) {
    const double inv_sqrt = 1.0 / std::sqrt(j_eig.values[k]);
    const double inv_val = 1.0 / j_eig.values[k];
    for (std::size_t p = 0; p < naux; ++p) {
      const double up = j_eig.vectors[p * naux + k];
      for (std::size_t q = 0; q < naux; ++q) {
        const double uq = j_eig.vectors[q * naux + k];
        w_metric[p * naux + q] += up * inv_sqrt * uq;
        j_inv[p * naux + q] += up * inv_val * uq;
      }
    }
  }

  // Canonical OBS orthogonalizer X = U_S s^{-1/2}.
  auto s_eig = tensor::cpu_symmetric_eigen(one_e.overlap, nbf, plan);
  std::vector<std::size_t> kept_mo;
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] > 1.0e-10) {
      kept_mo.push_back(k);
    }
  }
  const std::size_t n_mo = kept_mo.size();
  if (n_mo <= n_occ) {
    throw std::invalid_argument("OBS has insufficient linearly independent orbitals");
  }
  if (include_derivatives && n_mo < nbf) {
    throw std::invalid_argument(
        "SmoothPnoCcsd analytic forces require a full-rank OBS (reduced-rank overlap "
        "orthogonalizer derivatives are not supported)");
  }
  std::vector<double> ortho(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept_mo[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  // Whitened AO 3-center tensor B_ao [naux, nbf, nbf] = W * (mu nu | Q)^T.
  std::vector<double> b_ao(naux * nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, w_metric.data(), df.three_center.data(),
                   b_ao.data(), 1.0, 0.0, plan);

  auto diag_fock = [&](const std::vector<double>& fock, std::vector<double>& c_mo,
                       std::vector<double>& eps) {
    std::vector<double> tmp(nbf * n_mo, 0.0);
    std::vector<double> f_ortho(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, fock.data(), ortho.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), f_ortho.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < n_mo; ++i) {
      for (std::size_t j = i + 1; j < n_mo; ++j) {
        const double s = 0.5 * (f_ortho[i * n_mo + j] + f_ortho[j * n_mo + i]);
        f_ortho[i * n_mo + j] = s;
        f_ortho[j * n_mo + i] = s;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(f_ortho), n_mo, plan);
    eps = eig.values;
    c_mo.assign(nbf * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c_mo.data(), 1.0,
                     0.0, plan);
  };

  auto build_density = [&](const std::vector<double>& c, std::vector<double>& c_o,
                           std::vector<double>& d) {
    c_o.assign(nbf * n_occ, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        c_o[mu * n_occ + i] = c[mu * n_mo + i];
      }
    }
    d.assign(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_o.data(), c_o.data(), d.data(), 1.0, 0.0, plan);
  };

  std::vector<double> c_mo, eps, c_occ, density;
  if (!opts.initial_density.empty()) {
    if (opts.initial_density.size() != nbf_sq) {
      throw std::invalid_argument("SmoothPnoCcsd initial_density size must equal nbf * nbf");
    }
    // Seed initial Fock build from the projected warm-start spin-orbital density D0 = C_occ C_occ^T
    // (trace(D0 S) = n_occ) so cross-basis warm starts lock onto the same electronic root.
    std::vector<double> aux0(naux, 0.0), j0(nbf_sq, 0.0), k0(nbf_sq, 0.0), tmp0(nbf_sq, 0.0);
    tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), opts.initial_density.data(), aux0.data(), 2.0,
                     0.0, plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux0.data(), j0.data(), 1.0, 0.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, opts.initial_density.data(), tmp0.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, tmp0.data(), bp, k0.data(), 1.0, 1.0, plan);
    }
    std::vector<double> fock0(nbf_sq, 0.0);
    for (std::size_t idx = 0; idx < nbf_sq; ++idx) {
      fock0[idx] = one_e.hcore[idx] + j0[idx] - k0[idx];
    }
    diag_fock(fock0, c_mo, eps);
    build_density(c_mo, c_occ, density);
  } else {
    diag_fock(one_e.hcore, c_mo, eps);
    build_density(c_mo, c_occ, density);
  }

  constexpr std::size_t kMaxDiis = 8;
  std::vector<std::vector<double>> diis_f, diis_e;
  std::vector<double> aux_vec(naux, 0.0), coul(nbf_sq, 0.0), exch(nbf_sq, 0.0);
  std::vector<double> half_k(nbf * n_occ, 0.0), fock(nbf_sq, 0.0), tmp_fd(nbf_sq, 0.0);
  std::vector<double> fds(nbf_sq, 0.0), comm(nbf_sq, 0.0), comm_x(nbf * n_mo, 0.0);
  std::vector<double> err_mo(n_mo * n_mo, 0.0);

  double prev_e = std::numeric_limits<double>::quiet_NaN();
  double last_de = 1.0;
  double last_drms = 1.0;
  double last_grad = 1.0;
  bool converged = false;
  std::size_t iter_done = 0;

  for (std::size_t iter = 1; iter <= opts.scf_max_iterations; ++iter) {
    tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), density.data(), aux_vec.data(), 2.0, 0.0,
                     plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_vec.data(), coul.data(), 1.0, 0.0, plan);
    std::fill(exch.begin(), exch.end(), 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, bp, c_occ.data(), half_k.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, half_k.data(), half_k.data(), exch.data(), 1.0,
                       1.0, plan);
    }

    double e_elec = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fock[k] = one_e.hcore[k] + coul[k] - exch[k];
      e_elec += density[k] * (one_e.hcore[k] + fock[k]);
    }
    const double e_tot = one_e.nuclear_repulsion + e_elec;

    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fock.data(), density.data(), tmp_fd.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp_fd.data(), one_e.overlap.data(), fds.data(), 1.0,
                     0.0, plan);
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t j = 0; j < nbf; ++j) {
        comm[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, comm.data(), ortho.data(), comm_x.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), comm_x.data(), err_mo.data(), 1.0,
                     0.0, plan);
    double max_grad = 0.0;
    for (double v : err_mo) {
      max_grad = std::max(max_grad, std::abs(v));
    }

    if (diis_f.size() == kMaxDiis) {
      diis_f.erase(diis_f.begin());
      diis_e.erase(diis_e.begin());
    }
    diis_f.push_back(fock);
    diis_e.push_back(err_mo);

    std::vector<double> fock_extrap = fock;
    if (diis_f.size() >= 2) {
      const std::size_t m = diis_f.size();
      const std::size_t dim = m + 1;
      std::vector<double> bmat(dim * dim, 0.0);
      std::vector<double> rhs(dim, 0.0);
      double max_diag = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = i; j < m; ++j) {
          double dot = 0.0;
          for (std::size_t k = 0; k < err_mo.size(); ++k) {
            dot += diis_e[i][k] * diis_e[j][k];
          }
          bmat[i * dim + j] = dot;
          bmat[j * dim + i] = dot;
        }
        max_diag = std::max(max_diag, std::abs(bmat[i * dim + i]));
      }
      const double scale = max_diag > 1.0e-30 ? (1.0 / max_diag) : 1.0;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
          bmat[i * dim + j] *= scale;
        }
        bmat[i * dim + m] = -1.0;
        bmat[m * dim + i] = -1.0;
      }
      rhs[m] = -1.0;
      if (solve_linear_pivoted(bmat, rhs, dim)) {
        std::fill(fock_extrap.begin(), fock_extrap.end(), 0.0);
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t k = 0; k < nbf_sq; ++k) {
            fock_extrap[k] += rhs[i] * diis_f[i][k];
          }
        }
      }
    }

    const std::vector<double> prev_d = density;
    diag_fock(fock_extrap, c_mo, eps);
    build_density(c_mo, c_occ, density);

    double d_sq = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      const double diff = density[k] - prev_d[k];
      d_sq += diff * diff;
    }
    const double d_rms = std::sqrt(d_sq / static_cast<double>(nbf_sq));
    const double d_e = std::isfinite(prev_e) ? std::abs(e_tot - prev_e) : 1.0;
    prev_e = e_tot;
    last_de = d_e;
    last_drms = d_rms;
    last_grad = max_grad;
    iter_done = iter;

    // Keep configured scf_energy_tolerance strictly enforceable by default. Only when the caller
    // explicitly enables allow_scf_fp64_floor_fallback may a large scalar-FP64 system converge on
    // the machine-precision density/commutator floor (dRMS < 1e-13, max_grad < 1e-9).
    const bool tight_converged =
        d_e < opts.scf_energy_tolerance && d_rms < opts.scf_density_tolerance && max_grad < 1.0e-10;
    const double fp64_e_floor = std::max(opts.scf_energy_tolerance, 1.0e-13 * std::abs(e_tot));
    const bool fp64_floor_converged = opts.allow_scf_fp64_floor_fallback && d_e < fp64_e_floor &&
                                      d_rms < std::min(opts.scf_density_tolerance, 1.0e-13) &&
                                      max_grad < 1.0e-9;
    if (iter > 1 && (tight_converged || fp64_floor_converged)) {
      diag_fock(fock, c_mo, eps);
      converged = true;
      break;
    }
  }
  if (!converged) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3)
        << "closed-shell DF-RHF failed to converge in SmoothPnoCcsd (iter=" << iter_done
        << " dE=" << last_de << " dRMS=" << last_drms << " max_grad=" << last_grad << ")";
    throw std::runtime_error(oss.str());
  }

  // Transform whitened DF tensor to canonical MO basis: b_can [naux, n_mo, n_mo] only when needed.
  std::vector<double> b_can;
  if (build_canonical_b_mo) {
    b_can.assign(naux * n_mo * n_mo, 0.0);
    std::vector<double> half(nbf * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_mo.data(), half.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_mo.data(), half.data(),
                       b_can.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
    }
  }

  SmoothDfRhfRef ref;
  ref.total_energy = prev_e;
  ref.nbf = nbf;
  ref.n_mo = n_mo;
  ref.n_occ = n_occ;
  ref.n_vir = n_mo - n_occ;
  ref.naux = naux;
  ref.iterations = iter_done;
  ref.c_mo = std::move(c_mo);
  ref.eps = std::move(eps);
  ref.b_can = std::move(b_can);
  ref.j_inv = std::move(j_inv);
  ref.w_metric = std::move(w_metric);
  ref.j_eig = std::move(j_eig);
  ref.j_kept = std::move(j_kept);
  ref.s_eig = std::move(s_eig);
  ref.one_e = std::move(one_e);
  ref.df = std::move(df);
  return ref;
}

std::vector<double> apply_rhf_fock_response_mo(const SmoothDfRhfRef& ref,
                                               const std::vector<double>& p_mo,
                                               const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_mo = ref.n_mo;
  const std::size_t n_mo_sq = n_mo * n_mo;
  const std::size_t naux = ref.naux;
  std::vector<double> g_mo(n_mo_sq, 0.0);
  std::vector<double> aux_v(naux, 0.0);
  tensor::cpu_gemv('N', naux, n_mo_sq, ref.b_can.data(), p_mo.data(), aux_v.data(), 2.0, 0.0, plan);
  tensor::cpu_gemv('T', naux, n_mo_sq, ref.b_can.data(), aux_v.data(), g_mo.data(), 1.0, 0.0, plan);
  std::vector<double> bp(n_mo_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    const double* ba = ref.b_can.data() + a * n_mo_sq;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, ba, p_mo.data(), bp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp.data(), ba, g_mo.data(), -1.0, 1.0, plan);
  }
  return g_mo;
}

// Exact Daleckii-Krein pullback for the truncated spectral metric inverse J^+ = sum_{k in kept}
// (1 / lambda_k) u_k u_k^T: given cotangent bar_j_inv (dE = Tr(bar_j_inv * d(J^+))), returns
// symmetric bar_J (dE = Tr(bar_J * dJ)) including all retained-discarded subspace couplings.
std::vector<double> pullback_truncated_metric_inverse(const SmoothDfRhfRef& ref,
                                                      const std::vector<double>& bar_j_inv,
                                                      const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = ref.naux;
  std::vector<double> bar_sym(naux * naux, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = 0; q < naux; ++q) {
      bar_sym[p * naux + q] = 0.5 * (bar_j_inv[p * naux + q] + bar_j_inv[q * naux + p]);
    }
  }
  std::vector<double> tmp(naux * naux, 0.0), g_eig(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'N', naux, naux, naux, bar_sym.data(), ref.j_eig.vectors.data(), tmp.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', naux, naux, naux, ref.j_eig.vectors.data(), tmp.data(), g_eig.data(),
                   1.0, 0.0, plan);
  std::vector<bool> is_kept(naux, false);
  for (std::size_t k : ref.j_kept) is_kept[k] = true;
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = 0; q < naux; ++q) {
      const double lp = ref.j_eig.values[p];
      const double lq = ref.j_eig.values[q];
      double mult = 0.0;
      if (is_kept[p] && is_kept[q]) {
        mult = -1.0 / (lp * lq);
      } else if (is_kept[p] && !is_kept[q]) {
        mult = 1.0 / (lp * (lp - lq));
      } else if (!is_kept[p] && is_kept[q]) {
        mult = 1.0 / (lq * (lq - lp));
      }
      g_eig[p * naux + q] *= mult;
    }
  }
  std::vector<double> bar_j(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'N', naux, naux, naux, ref.j_eig.vectors.data(), g_eig.data(), tmp.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', naux, naux, naux, tmp.data(), ref.j_eig.vectors.data(), bar_j.data(),
                   1.0, 0.0, plan);
  return bar_j;
}

std::vector<double> compute_df_rhf_forces(const SmoothDfRhfRef& ref,
                                          const tensor::CpuLinalgPlan& plan) {
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_occ = ref.n_occ;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t naux = ref.naux;
  const std::size_t ncoord = ref.one_e.nuclear_repulsion_derivative.size();

  std::vector<double> c_o(nbf * n_occ, 0.0), c_oe(nbf * n_occ, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double c = ref.c_mo[mu * n_mo + i];
      c_o[mu * n_occ + i] = c;
      c_oe[mu * n_occ + i] = c * ref.eps[i];
    }
  }
  std::vector<double> d_ao(nbf_sq, 0.0), w_ao(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_o.data(), c_o.data(), d_ao.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_oe.data(), c_o.data(), w_ao.data(), 1.0, 0.0, plan);

  std::vector<double> t_d(naux, 0.0), c_d(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, ref.df.three_center.data(), d_ao.data(), t_d.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('N', naux, naux, ref.j_inv.data(), t_d.data(), c_d.data(), 1.0, 0.0, plan);

  std::vector<double> t_occ(naux * nbf * n_occ, 0.0), ao_slice(nbf_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + a];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ao_slice.data(), c_o.data(),
                     t_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
  }
  std::vector<double> f_occ(naux * nbf * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', naux, nbf * n_occ, naux, ref.j_inv.data(), t_occ.data(), f_occ.data(),
                   1.0, 0.0, plan);

  std::vector<double> w_3c(nbf_sq * naux, 0.0), f_oo(naux * n_occ * n_occ, 0.0);
  std::vector<double> tmp_mo(nbf * n_occ, 0.0), k_slice(nbf_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, c_o.data(), f_occ.data() + a * nbf * n_occ,
                     f_oo.data() + a * n_occ * n_occ, 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_occ, n_occ, c_o.data(), f_oo.data() + a * n_occ * n_occ,
                     tmp_mo.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, tmp_mo.data(), c_o.data(), k_slice.data(), 1.0, 0.0,
                     plan);
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      w_3c[mn * naux + a] = 4.0 * c_d[a] * d_ao[mn] - 2.0 * k_slice[mn];
    }
  }
  std::vector<double> w_metric(naux * naux, 0.0);
  if (ref.j_kept.size() == naux) {
    tensor::cpu_gemm('N', 'T', naux, naux, n_occ * n_occ, f_oo.data(), f_oo.data(), w_metric.data(),
                     1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] -= 2.0 * c_d[a] * c_d[b];
      }
    }
  } else {
    // Truncated DF metric spectral inverse: include exact retained-discarded subspace pullback.
    std::vector<double> t_oo(naux * n_occ * n_occ, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, c_o.data(), t_occ.data() + a * nbf * n_occ,
                       t_oo.data() + a * n_occ * n_occ, 1.0, 0.0, plan);
    }
    std::vector<double> bar_j_inv(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'T', naux, naux, n_occ * n_occ, t_oo.data(), t_oo.data(),
                     bar_j_inv.data(), -1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] += 2.0 * t_d[a] * t_d[b];
      }
    }
    w_metric = pullback_truncated_metric_inverse(ref, bar_j_inv, plan);
  }

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = ref.one_e.nuclear_repulsion_derivative[coord];
    const double* dh = ref.one_e.hcore_derivative.data() + coord * nbf_sq;
    const double* ds = ref.one_e.overlap_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += 2.0 * d_ao[mn] * dh[mn] - 2.0 * w_ao[mn] * ds[mn];
    }
    const double* d3c = ref.df.three_center_derivative.data() + coord * nbf_sq * naux;
    for (std::size_t k = 0; k < nbf_sq * naux; ++k) {
      g += w_3c[k] * d3c[k];
    }
    const double* dj = ref.df.metric_derivative.data() + coord * naux * naux;
    for (std::size_t k = 0; k < naux * naux; ++k) {
      g += w_metric[k] * dj[k];
    }
    forces[coord] = -g;
  }
  return forces;
}

void accumulate_rhf_skeleton_fock_gradient(const SmoothDfRhfRef& ref,
                                           const std::vector<double>& p_ao,
                                           const tensor::CpuLinalgPlan& plan,
                                           std::vector<double>& grad) {
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_occ = ref.n_occ;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t naux = ref.naux;
  const std::size_t ncoord = grad.size();

  std::vector<double> c_o(nbf * n_occ, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_o[mu * n_occ + i] = ref.c_mo[mu * n_mo + i];
    }
  }
  std::vector<double> d_ao(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_o.data(), c_o.data(), d_ao.data(), 1.0, 0.0, plan);

  std::vector<double> t_d(naux, 0.0), t_p(naux, 0.0), c_d(naux, 0.0), c_p(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, ref.df.three_center.data(), d_ao.data(), t_d.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('T', nbf_sq, naux, ref.df.three_center.data(), p_ao.data(), t_p.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('N', naux, naux, ref.j_inv.data(), t_d.data(), c_d.data(), 1.0, 0.0, plan);
  tensor::cpu_gemv('N', naux, naux, ref.j_inv.data(), t_p.data(), c_p.data(), 1.0, 0.0, plan);

  std::vector<double> t_occ(naux * nbf * n_occ, 0.0), ao_slice(nbf_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + a];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ao_slice.data(), c_o.data(),
                     t_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
  }
  std::vector<double> f_occ(naux * nbf * n_occ, 0.0), pf_occ(naux * nbf * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', naux, nbf * n_occ, naux, ref.j_inv.data(), t_occ.data(), f_occ.data(),
                   1.0, 0.0, plan);
  for (std::size_t a = 0; a < naux; ++a) {
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, p_ao.data(), f_occ.data() + a * nbf * n_occ,
                     pf_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
  }

  std::vector<double> w_3c(nbf_sq * naux, 0.0), k_slice(nbf_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, pf_occ.data() + a * nbf * n_occ, c_o.data(),
                     k_slice.data(), 1.0, 0.0, plan);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        const double k_sym = 0.5 * (k_slice[mu * nbf + nu] + k_slice[nu * nbf + mu]);
        w_3c[(mu * nbf + nu) * naux + a] =
            2.0 * (c_d[a] * p_ao[mu * nbf + nu] + c_p[a] * d_ao[mu * nbf + nu]) - 2.0 * k_sym;
      }
    }
  }
  std::vector<double> w_metric(naux * naux, 0.0);
  if (ref.j_kept.size() == naux) {
    tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ, pf_occ.data(), f_occ.data(),
                     w_metric.data(), 1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] -= 2.0 * c_p[a] * c_d[b];
      }
    }
  } else {
    // Truncated DF metric spectral inverse: include exact retained-discarded subspace pullback.
    std::vector<double> pt_occ(naux * nbf * n_occ, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, p_ao.data(), t_occ.data() + a * nbf * n_occ,
                       pt_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
    }
    std::vector<double> bar_j_inv(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ, pt_occ.data(), t_occ.data(),
                     bar_j_inv.data(), -1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] += 2.0 * t_p[a] * t_d[b];
      }
    }
    w_metric = pullback_truncated_metric_inverse(ref, bar_j_inv, plan);
  }

  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = 0.0;
    const double* dh = ref.one_e.hcore_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += p_ao[mn] * dh[mn];
    }
    const double* d3c = ref.df.three_center_derivative.data() + coord * nbf_sq * naux;
    for (std::size_t k = 0; k < nbf_sq * naux; ++k) {
      g += w_3c[k] * d3c[k];
    }
    const double* dj = ref.df.metric_derivative.data() + coord * naux * naux;
    for (std::size_t k = 0; k < naux * naux; ++k) {
      g += w_metric[k] * dj[k];
    }
    grad[coord] += g;
  }
}

// Evaluate exact closed-shell T1-dressed DF-RCCSD residuals R1, R2 in arbitrary (canonical or
// localized) occupied basis with ZERO O(V^4) ERI tensor allocation (streaming 4-virtual ladder
// through build-time AOT ucc_df_ladder_primal).
CcsdResidualCache eval_t1_dressed_ccsd_residual(
    std::size_t n_occ, std::size_t n_vir, std::size_t n_aux, std::size_t ladder_aux_tile,
    const std::vector<double>& t1, const std::vector<double>& t2, const std::vector<double>& b_loc,
    const std::vector<double>& f_loc, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  CcsdResidualCache c;
  c.h_eff = f_loc;
  {
    std::vector<double> tr_coul(n_aux, 0.0);
    std::vector<double> b_mo_ko(n_mo * n_aux * n_occ, 0.0);
    std::vector<double> b_ko_mo(n_aux * n_occ * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* bp = b_loc.data() + p * n_mo * n_mo;
      double tr_oo = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) {
        tr_oo += bp[k * n_mo + k];
        std::copy_n(bp + k * n_mo, n_mo, b_ko_mo.data() + (p * n_occ + k) * n_mo);
      }
      tr_coul[p] = -2.0 * tr_oo;
      for (std::size_t r = 0; r < n_mo; ++r) {
        std::copy_n(bp + r * n_mo, n_occ, b_mo_ko.data() + r * (n_aux * n_occ) + p * n_occ);
      }
    }
    tensor::cpu_gemv('T', n_aux, n_mo * n_mo, b_loc.data(), tr_coul.data(), c.h_eff.data(), 1.0,
                     1.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_aux * n_occ, b_mo_ko.data(), b_ko_mo.data(),
                     c.h_eff.data(), 1.0, 1.0, plan);
  }

  c.l_bra.assign(n_mo * n_mo, 0.0);
  c.l_ket.assign(n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_mo; ++p) {
    c.l_bra[p * n_mo + p] = 1.0;
    c.l_ket[p * n_mo + p] = 1.0;
  }
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      c.l_bra[i * n_mo + (n_occ + a)] = -t1[i * n_vir + a];
      c.l_ket[(n_occ + a) * n_mo + i] = t1[i * n_vir + a];
    }
  }

  std::vector<double> tmp_mo(n_mo * n_mo, 0.0);
  c.f_t.assign(n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.h_eff.data(), c.l_ket.data(), tmp_mo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), tmp_mo.data(), c.f_t.data(), 1.0,
                   0.0, plan);

  c.b_t.assign(n_aux * n_mo * n_mo, 0.0);
  {
    // Exact sparse-block T1 dressing: L_ket = I + [0,0; T1^T,0], L_bra = I - [0,T1; 0,0].
    //   1. tmp = B * L_ket: tmp[p, r, i] = B[p, r, i] + sum_a B[p, r, n_occ+a] * t1[i, a]
    //                       tmp[p, r, n_occ+a] = B[p, r, n_occ+a]
    //   2. B_t = L_bra^T * tmp: B_t[p, i, :] = tmp[p, i, :]
    //                           B_t[p, n_occ+a, :] = tmp[p, n_occ+a, :] - sum_i t1[i, a] * tmp[p,
    //                           i, :]
    c.b_t = b_loc;
    if (n_occ > 0 && n_vir > 0 && n_aux > 0) {
      // Batch auxiliary indices within a strict 16 MiB scratch cap by reusing two buffers
      // (`buf_v` of size `pmo * n_vir` and `buf_o` of size `pmo * n_occ`, combined size exactly
      // `p_block * n_mo * n_mo * sizeof(double)`) across the ket and bra updates. When a single
      // auxiliary slice exceeds 16 MiB, tile rows/columns per auxiliary slice so peak scratch stays
      // strictly <= 16 MiB without duplicating the full DF tensor.
      constexpr std::size_t kBtDressCapBytes = 16ULL << 20;
      const std::size_t bytes_per_p = std::max<std::size_t>(1, n_mo * n_mo * sizeof(double));
      if (bytes_per_p <= kBtDressCapBytes) {
        const std::size_t p_block = std::min(n_aux, kBtDressCapBytes / bytes_per_p);
        const std::size_t max_pmo = p_block * n_mo;
        std::vector<double> buf_v(max_pmo * n_vir, 0.0);
        std::vector<double> buf_o(max_pmo * n_occ, 0.0);
        for (std::size_t p0 = 0; p0 < n_aux; p0 += p_block) {
          const std::size_t pb = std::min(p_block, n_aux - p0);
          const std::size_t pmo = pb * n_mo;
          const double* b_blk = b_loc.data() + p0 * n_mo * n_mo;
          double* bt_blk = c.b_t.data() + p0 * n_mo * n_mo;
          // Ket update: buf_v holds B[:, :, vir] [pmo, n_vir], buf_o holds delta [pmo, n_occ].
          for (std::size_t r = 0; r < pmo; ++r) {
            std::copy_n(b_blk + r * n_mo + n_occ, n_vir, buf_v.data() + r * n_vir);
          }
          tensor::cpu_gemm('N', 'T', pmo, n_occ, n_vir, buf_v.data(), t1.data(), buf_o.data(), 1.0,
                           0.0, plan);
          for (std::size_t r = 0; r < pmo; ++r) {
            double* dst = bt_blk + r * n_mo;
            const double* add = buf_o.data() + r * n_occ;
            for (std::size_t i = 0; i < n_occ; ++i) dst[i] += add[i];
          }
          // Bra update: reuse buf_o as tmp_o_pm [n_occ, pmo] and buf_v as d_v_pm [n_vir, pmo].
          for (std::size_t lp = 0; lp < pb; ++lp) {
            const double* btp = bt_blk + lp * n_mo * n_mo;
            for (std::size_t i = 0; i < n_occ; ++i) {
              std::copy_n(btp + i * n_mo, n_mo, buf_o.data() + (i * pb + lp) * n_mo);
            }
          }
          tensor::cpu_gemm('T', 'N', n_vir, pmo, n_occ, t1.data(), buf_o.data(), buf_v.data(), -1.0,
                           0.0, plan);
          for (std::size_t lp = 0; lp < pb; ++lp) {
            double* btp = bt_blk + lp * n_mo * n_mo;
            for (std::size_t a = 0; a < n_vir; ++a) {
              double* dst = btp + (n_occ + a) * n_mo;
              const double* add = buf_v.data() + (a * pb + lp) * n_mo;
              for (std::size_t s = 0; s < n_mo; ++s) dst[s] += add[s];
            }
          }
        }
      } else {
        // Low-scratch row/column-tiled fallback when a single [n_mo, n_mo] slice > 16 MiB.
        const std::size_t bytes_per_line = std::max<std::size_t>(1, n_mo * sizeof(double));
        const std::size_t tile =
            std::min(n_mo, std::max<std::size_t>(1, kBtDressCapBytes / bytes_per_line));
        std::vector<double> buf_v(tile * n_vir, 0.0);
        std::vector<double> buf_o(tile * n_occ, 0.0);
        for (std::size_t p = 0; p < n_aux; ++p) {
          const double* bp = b_loc.data() + p * n_mo * n_mo;
          double* btp = c.b_t.data() + p * n_mo * n_mo;
          for (std::size_t r0 = 0; r0 < n_mo; r0 += tile) {
            const std::size_t rb = std::min(tile, n_mo - r0);
            for (std::size_t r = 0; r < rb; ++r) {
              std::copy_n(bp + (r0 + r) * n_mo + n_occ, n_vir, buf_v.data() + r * n_vir);
            }
            tensor::cpu_gemm('N', 'T', rb, n_occ, n_vir, buf_v.data(), t1.data(), buf_o.data(), 1.0,
                             0.0, plan);
            for (std::size_t r = 0; r < rb; ++r) {
              double* dst = btp + (r0 + r) * n_mo;
              const double* add = buf_o.data() + r * n_occ;
              for (std::size_t i = 0; i < n_occ; ++i) dst[i] += add[i];
            }
          }
          for (std::size_t s0 = 0; s0 < n_mo; s0 += tile) {
            const std::size_t sb = std::min(tile, n_mo - s0);
            for (std::size_t i = 0; i < n_occ; ++i) {
              std::copy_n(btp + i * n_mo + s0, sb, buf_o.data() + i * sb);
            }
            tensor::cpu_gemm('T', 'N', n_vir, sb, n_occ, t1.data(), buf_o.data(), buf_v.data(),
                             -1.0, 0.0, plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              double* dst = btp + (n_occ + a) * n_mo + s0;
              const double* add = buf_v.data() + a * sb;
              for (std::size_t s = 0; s < sb; ++s) dst[s] += add[s];
            }
          }
        }
      }
    }
    std::vector<double> tr_coul(n_aux, 0.0);
    std::vector<double> bt_mo_ko(n_mo * n_aux * n_occ, 0.0);
    std::vector<double> bt_ko_mo(n_aux * n_occ * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* btp = c.b_t.data() + p * n_mo * n_mo;
      double tr_oo = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) {
        tr_oo += btp[k * n_mo + k];
        std::copy_n(btp + k * n_mo, n_mo, bt_ko_mo.data() + (p * n_occ + k) * n_mo);
      }
      tr_coul[p] = 2.0 * tr_oo;
      for (std::size_t r = 0; r < n_mo; ++r) {
        std::copy_n(btp + r * n_mo, n_occ, bt_mo_ko.data() + r * (n_aux * n_occ) + p * n_occ);
      }
    }
    tensor::cpu_gemv('T', n_aux, n_mo * n_mo, c.b_t.data(), tr_coul.data(), c.f_t.data(), 1.0, 1.0,
                     plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_aux * n_occ, bt_mo_ko.data(), bt_ko_mo.data(),
                     c.f_t.data(), -1.0, 1.0, plan);
  }

  c.bt_oo.assign(n_aux * oo, 0.0);
  c.bt_ov.assign(n_aux * ov, 0.0);
  c.bt_vo.assign(n_aux * ov, 0.0);
  c.bt_vv.assign(n_aux * vv, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* btp = c.b_t.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        c.bt_oo[(p * n_occ + i) * n_occ + j] = btp[i * n_mo + j];
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        c.bt_ov[(p * n_occ + i) * n_vir + a] = btp[i * n_mo + (n_occ + a)];
        c.bt_vo[(p * n_vir + a) * n_occ + i] = btp[(n_occ + a) * n_mo + i];
      }
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        c.bt_vv[(p * n_vir + a) * n_vir + b] = btp[(n_occ + a) * n_mo + (n_occ + b)];
      }
    }
  }

  c.g_ovov.assign(ov * ov, 0.0);
  c.g_vovo.assign(ov * ov, 0.0);
  c.g_voov.assign(ov * ov, 0.0);
  c.g_vvoo.assign(vv * oo, 0.0);
  c.g_oooo.assign(oo * oo, 0.0);
  c.g_ooov.assign(oo * ov, 0.0);
  tensor::cpu_gemm('T', 'N', ov, ov, n_aux, c.bt_ov.data(), c.bt_ov.data(), c.g_ovov.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', ov, ov, n_aux, c.bt_vo.data(), c.bt_vo.data(), c.g_vovo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', ov, ov, n_aux, c.bt_vo.data(), c.bt_ov.data(), c.g_voov.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', vv, oo, n_aux, c.bt_vv.data(), c.bt_oo.data(), c.g_vvoo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', oo, oo, n_aux, c.bt_oo.data(), c.bt_oo.data(), c.g_oooo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', oo, ov, n_aux, c.bt_oo.data(), c.bt_ov.data(), c.g_ooov.data(), 1.0,
                   0.0, plan);

  c.u2.assign(oo * vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          c.u2[(i * n_occ + j) * vv + a * n_vir + b] =
              2.0 * t2[(i * n_occ + j) * vv + a * n_vir + b] -
              t2[(i * n_occ + j) * vv + b * n_vir + a];
        }
      }
    }
  }

  // R1[i, a] via factored DF contraction (eliminates O(n_aux * O * V^3) g_vvov assembly)
  // plus BLAS-3 g_ooov * u2 pullback.
  c.r1.assign(ov, 0.0);
  {
    // (1) sum_{j, b, ch, P} u2[i, j, b, ch] * bt_ov[P, j, ch] * bt_vv[P, a, b]
    std::vector<double> u2_ib_jc(ov * ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* uij = c.u2.data() + (i * n_occ + j) * vv;
        for (std::size_t b = 0; b < n_vir; ++b) {
          std::copy_n(uij + b * n_vir, n_vir, u2_ib_jc.data() + (i * n_vir + b) * ov + j * n_vir);
        }
      }
    }
    std::vector<double> x_ib_p(ov * n_aux, 0.0);
    tensor::cpu_gemm('N', 'T', ov, n_aux, ov, u2_ib_jc.data(), c.bt_ov.data(), x_ib_p.data(), 1.0,
                     0.0, plan);
    // Bound R1 packing buffers via auxiliary blocks (<= 16 MiB); executes as a single GEMM
    // whenever `n_aux` fits in one block, and uses zero-copy per-auxiliary slices when a single
    // slice's packed buffers would exceed 16 MiB.
    constexpr std::size_t kR1PackCapBytes = 16ULL << 20;
    const std::size_t bytes_per_p = std::max<std::size_t>(1, (vv + ov) * sizeof(double));
    if (bytes_per_p <= kR1PackCapBytes) {
      const std::size_t p_block = std::min(n_aux, kR1PackCapBytes / bytes_per_p);
      std::vector<double> x_i_pb(n_occ * p_block * n_vir, 0.0);
      std::vector<double> bt_a_pb(n_vir * p_block * n_vir, 0.0);
      for (std::size_t p0 = 0; p0 < n_aux; p0 += p_block) {
        const std::size_t pb = std::min(p_block, n_aux - p0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double* src = x_ib_p.data() + (i * n_vir + b) * n_aux + p0;
            for (std::size_t lp = 0; lp < pb; ++lp) {
              x_i_pb[(i * pb + lp) * n_vir + b] = src[lp];
            }
          }
        }
        for (std::size_t lp = 0; lp < pb; ++lp) {
          const std::size_t p = p0 + lp;
          for (std::size_t a = 0; a < n_vir; ++a) {
            std::copy_n(c.bt_vv.data() + (p * n_vir + a) * n_vir, n_vir,
                        bt_a_pb.data() + (a * pb + lp) * n_vir);
          }
        }
        tensor::cpu_gemm('N', 'T', n_occ, n_vir, pb * n_vir, x_i_pb.data(), bt_a_pb.data(),
                         c.r1.data(), 1.0, (p0 == 0) ? 0.0 : 1.0, plan);
      }
    } else {
      // Low-scratch path (only O*V slice buffer, zero V*V pack) when one aux slice exceeds 16 MiB.
      std::vector<double> x_ib_slice(ov, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t ib = 0; ib < ov; ++ib) x_ib_slice[ib] = x_ib_p[ib * n_aux + p];
        tensor::cpu_gemm('N', 'T', n_occ, n_vir, n_vir, x_ib_slice.data(), c.bt_vv.data() + p * vv,
                         c.r1.data(), 1.0, (p == 0) ? 0.0 : 1.0, plan);
      }
    }

    // (2) -sum_{k, j, b} g_ooov[k, i, j, b] * u2[k, j, a, b] via single BLAS-3 DGEMM.
    std::vector<double> gooov_i_kjb(n_occ * oo * n_vir, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(c.g_ooov.data() + (k * n_occ + i) * ov, ov,
                    gooov_i_kjb.data() + (i * n_occ + k) * ov);
      }
    }
    std::vector<double> u2_a_kjb(n_vir * oo * n_vir, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const std::size_t kj = k * n_occ + j;
        const double* ukj = c.u2.data() + kj * vv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          std::copy_n(ukj + a * n_vir, n_vir, u2_a_kjb.data() + (a * oo + kj) * n_vir);
        }
      }
    }
    tensor::cpu_gemm('N', 'T', n_occ, n_vir, oo * n_vir, gooov_i_kjb.data(), u2_a_kjb.data(),
                     c.r1.data(), -1.0, 1.0, plan);

    // (3) + f_t[a, i] + sum_{j, b} f_t[j, b] * u2[i, j, a, b]
    std::vector<double> f_ov_vec(ov, 0.0);
    for (std::size_t j = 0; j < n_occ; ++j) {
      std::copy_n(c.f_t.data() + j * n_mo + n_occ, n_vir, f_ov_vec.data() + j * n_vir);
    }
    tensor::cpu_gemv('N', ov, ov, u2_ib_jc.data(), f_ov_vec.data(), c.r1.data(), 1.0, 1.0, plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        c.r1[i * n_vir + a] += c.f_t[(n_occ + a) * n_mo + i];
      }
    }
  }

  // Intermediates F_vv (BLAS O^2 V^3), F_oo (BLAS O^3 V^2), W_oooo (BLAS O^4 V^2)
  c.f_vv.assign(vv, 0.0);
  {
    std::vector<double> u2_a_kld(n_vir * oo * n_vir, 0.0);
    std::vector<double> g_c_kld(n_vir * oo * n_vir, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        const std::size_t kl = k * n_occ + l;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            u2_a_kld[(a * oo + kl) * n_vir + d] = c.u2[kl * vv + a * n_vir + d];
            g_c_kld[(a * oo + kl) * n_vir + d] = c.g_ovov[(k * n_vir + a) * ov + (l * n_vir + d)];
          }
        }
      }
    }
    tensor::cpu_gemm('N', 'T', n_vir, n_vir, oo * n_vir, u2_a_kld.data(), g_c_kld.data(),
                     c.f_vv.data(), -1.0, 0.0, plan);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        c.f_vv[a * n_vir + ch] += c.f_t[(n_occ + a) * n_mo + (n_occ + ch)];
      }
    }
  }
  c.f_oo.assign(oo, 0.0);
  {
    std::vector<double> g_k_lcd(n_occ * n_occ * vv, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        const double* grow = c.g_ovov.data() + (k * n_vir + ch) * ov;
        for (std::size_t l = 0; l < n_occ; ++l) {
          std::copy_n(grow + l * n_vir, n_vir,
                      g_k_lcd.data() + ((k * n_occ + l) * n_vir + ch) * n_vir);
        }
      }
    }
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ * vv, g_k_lcd.data(), c.u2.data(), c.f_oo.data(),
                     1.0, 0.0, plan);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        c.f_oo[k * n_occ + i] += c.f_t[k * n_mo + i];
      }
    }
  }
  c.w_oooo.assign(oo * oo, 0.0);
  {
    std::vector<double> g_kl_cd(oo * vv, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        const std::size_t kl = k * n_occ + l;
        for (std::size_t ch = 0; ch < n_vir; ++ch) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            g_kl_cd[kl * vv + ch * n_vir + d] = c.g_ovov[(k * n_vir + ch) * ov + (l * n_vir + d)];
          }
        }
      }
    }
    tensor::cpu_gemm('N', 'T', oo, oo, vv, g_kl_cd.data(), t2.data(), c.w_oooo.data(), 1.0, 0.0,
                     plan);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            c.w_oooo[(k * n_occ + l) * oo + (i * n_occ + j)] +=
                c.g_oooo[(k * n_occ + i) * oo + (l * n_occ + j)];
          }
        }
      }
    }
  }
  // Vectorized O^3 V^3 contractions for W1 and W2 via ov x ov BLAS DGEMM:
  //   W1_mat[(k,c),(j,b)] = (G_coul - 0.5 G_ex) @ T_jlbd - 0.5 G_coul @ T_ljbd
  //   W2_mat[(k,c),(j,b)] = -0.5 G_ex @ T_ljbd
  std::vector<double> g_ex(ov * ov, 0.0), g_coul_half_ex(ov * ov, 0.0);
  std::vector<double> t_jlbd(ov * ov, 0.0), t_ljbd(ov * ov, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t ch = 0; ch < n_vir; ++ch) {
      const std::size_t kc = k * n_vir + ch;
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t d = 0; d < n_vir; ++d) {
          const std::size_t ld = l * n_vir + d;
          const double gc = c.g_ovov[kc * ov + ld];
          const double ge = c.g_ovov[(k * n_vir + d) * ov + (l * n_vir + ch)];
          g_ex[kc * ov + ld] = ge;
          g_coul_half_ex[kc * ov + ld] = gc - 0.5 * ge;
        }
      }
    }
  }
  for (std::size_t l = 0; l < n_occ; ++l) {
    for (std::size_t d = 0; d < n_vir; ++d) {
      const std::size_t ld = l * n_vir + d;
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t jb = j * n_vir + b;
          t_jlbd[ld * ov + jb] = t2[(j * n_occ + l) * vv + b * n_vir + d];
          t_ljbd[ld * ov + jb] = t2[(l * n_occ + j) * vv + b * n_vir + d];
        }
      }
    }
  }
  std::vector<double> w1_mat(ov * ov, 0.0), w2_mat(ov * ov, 0.0);
  tensor::cpu_gemm('N', 'N', ov, ov, ov, g_coul_half_ex.data(), t_jlbd.data(), w1_mat.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'N', ov, ov, ov, c.g_ovov.data(), t_ljbd.data(), w1_mat.data(), -0.5, 1.0,
                   plan);
  tensor::cpu_gemm('N', 'N', ov, ov, ov, g_ex.data(), t_ljbd.data(), w2_mat.data(), -0.5, 0.0,
                   plan);
  c.w1.assign(ov * ov, 0.0);
  c.w2.assign(ov * ov, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        const std::size_t kc = k * n_vir + ch;
        for (std::size_t j = 0; j < n_occ; ++j) {
          const std::size_t jb = j * n_vir + b;
          const std::size_t idx = ((k * n_vir + b) * n_vir + ch) * n_occ + j;
          c.w1[idx] = c.g_voov[(b * n_occ + j) * ov + kc] + w1_mat[kc * ov + jb];
          c.w2[idx] = c.g_vvoo[(b * n_vir + ch) * oo + (k * n_occ + j)] + w2_mat[kc * ov + jb];
        }
      }
    }
  }

  // 4-virtual DF ladder via closed-shell BLAS-3 DGEMM with pair symmetry i <= j:
  //   R2_ladder[ij, a, b] = sum_{P, c, d} bt_vv[P, a, c] * t2[ij, c, d] * bt_vv[P, b, d].
  // Uses a bounded a-tile V_abcd contraction (<= 16 * V^3 scratch, zero O(V^4) allocation)
  // whenever it performs fewer FLOPs than looping over individual auxiliary functions P.
  (void)ladder_aux_tile;
  c.r2.assign(oo * vv, 0.0);
  {
    const std::size_t oo_tri = n_occ * (n_occ + 1) / 2;
    std::vector<double> r2_tri(oo_tri * vv, 0.0);
    constexpr std::size_t kLadderHostCapBytes = 64ULL << 20;
    constexpr std::size_t kMaxTileA = 16;
    std::size_t tiled_max_ba = 0;
    if (n_vir > 0 && oo_tri > 0 && n_aux > 0 && n_vir * (n_aux + oo_tri) < 2 * n_aux * oo_tri) {
      // Charge both live `r2_tri` and `t2_cd_t` buffers against the 64 MiB scratch cap.
      const std::size_t fixed_bytes = 2 * vv * oo_tri * sizeof(double);
      const std::size_t bytes_per_a =
          (n_aux * n_vir + 2 * n_vir * vv + n_vir * oo_tri) * sizeof(double);
      if (bytes_per_a > 0 && kLadderHostCapBytes > fixed_bytes) {
        tiled_max_ba = std::min<std::size_t>(
            kMaxTileA, std::min(n_vir, (kLadderHostCapBytes - fixed_bytes) / bytes_per_a));
      }
    }
    if (tiled_max_ba > 0) {
      std::vector<double> t2_cd_t(vv * oo_tri, 0.0);
      std::size_t tri = 0;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = i; j < n_occ; ++j, ++tri) {
          const double* tij = t2.data() + (i * n_occ + j) * vv;
          for (std::size_t cd = 0; cd < vv; ++cd) {
            t2_cd_t[cd * oo_tri + tri] = tij[cd];
          }
        }
      }
      const std::size_t max_ba = tiled_max_ba;
      std::vector<double> bt_tile(n_aux * max_ba * n_vir, 0.0);
      std::vector<double> v_ac_bd(max_ba * n_vir * vv, 0.0);
      std::vector<double> v_ab_cd(max_ba * n_vir * vv, 0.0);
      std::vector<double> r_ab_t(max_ba * n_vir * oo_tri, 0.0);
      for (std::size_t a0 = 0; a0 < n_vir; a0 += max_ba) {
        const std::size_t ba = std::min(max_ba, n_vir - a0);
        const std::size_t bav = ba * n_vir;
        for (std::size_t p = 0; p < n_aux; ++p) {
          std::copy_n(c.bt_vv.data() + p * vv + a0 * n_vir, bav, bt_tile.data() + p * bav);
        }
        tensor::cpu_gemm('T', 'N', bav, vv, n_aux, bt_tile.data(), c.bt_vv.data(), v_ac_bd.data(),
                         1.0, 0.0, plan);
        for (std::size_t da = 0; da < ba; ++da) {
          for (std::size_t ch = 0; ch < n_vir; ++ch) {
            const double* src_ac = v_ac_bd.data() + (da * n_vir + ch) * vv;
            for (std::size_t b = 0; b < n_vir; ++b) {
              std::copy_n(src_ac + b * n_vir, n_vir,
                          v_ab_cd.data() + (da * n_vir + b) * vv + ch * n_vir);
            }
          }
        }
        tensor::cpu_gemm('N', 'N', bav, oo_tri, vv, v_ab_cd.data(), t2_cd_t.data(), r_ab_t.data(),
                         1.0, 0.0, plan);
        for (std::size_t da = 0; da < ba; ++da) {
          const std::size_t a = a0 + da;
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double* src = r_ab_t.data() + (da * n_vir + b) * oo_tri;
            const std::size_t ab = a * n_vir + b;
            for (std::size_t t = 0; t < oo_tri; ++t) {
              r2_tri[t * vv + ab] = src[t];
            }
          }
        }
      }
      work_acc += vv * vv * (n_aux + oo_tri);
    } else {
      std::vector<double> t2_c_ijd(n_vir * oo_tri * n_vir, 0.0);
      std::size_t tri = 0;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = i; j < n_occ; ++j, ++tri) {
          const double* tij = t2.data() + (i * n_occ + j) * vv;
          for (std::size_t ch = 0; ch < n_vir; ++ch) {
            std::copy_n(tij + ch * n_vir, n_vir, t2_c_ijd.data() + (ch * oo_tri + tri) * n_vir);
          }
        }
      }
      std::vector<double> x_a_ijd(n_vir * oo_tri * n_vir, 0.0);
      std::vector<double> x_ija_d(oo_tri * vv, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        const double* bp = c.bt_vv.data() + p * vv;
        tensor::cpu_gemm('N', 'N', n_vir, oo_tri * n_vir, n_vir, bp, t2_c_ijd.data(),
                         x_a_ijd.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t t = 0; t < oo_tri; ++t) {
            std::copy_n(x_a_ijd.data() + (a * oo_tri + t) * n_vir, n_vir,
                        x_ija_d.data() + (t * n_vir + a) * n_vir);
          }
        }
        tensor::cpu_gemm('N', 'T', oo_tri * n_vir, n_vir, n_vir, x_ija_d.data(), bp, r2_tri.data(),
                         1.0, 1.0, plan);
      }
      work_acc += 2 * n_aux * oo_tri * n_vir * n_vir * n_vir;
    }
    std::size_t tri = 0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = i; j < n_occ; ++j, ++tri) {
        const double* src = r2_tri.data() + tri * vv;
        double* dst_ij = c.r2.data() + (i * n_occ + j) * vv;
        std::copy_n(src, vv, dst_ij);
        if (i != j) {
          double* dst_ji = c.r2.data() + (j * n_occ + i) * vv;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              dst_ji[b * n_vir + a] = src[a * n_vir + b];
            }
          }
        }
      }
    }
  }

  // Vectorized O^3 V^3 ring contractions for r2_half via ov x ov BLAS DGEMM.
  std::vector<double> u2_iakc(ov * ov, 0.0), t2_iakc(ov * ov, 0.0), t2_jakc(ov * ov, 0.0);
  std::vector<double> w1_kcjb(ov * ov, 0.0), w2_kcjb(ov * ov, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      const std::size_t ia = i * n_vir + a;
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t ch = 0; ch < n_vir; ++ch) {
          const std::size_t kc = k * n_vir + ch;
          u2_iakc[ia * ov + kc] = c.u2[(i * n_occ + k) * vv + a * n_vir + ch];
          t2_iakc[ia * ov + kc] = t2[(i * n_occ + k) * vv + a * n_vir + ch];
          t2_jakc[ia * ov + kc] = t2[(k * n_occ + i) * vv + a * n_vir + ch];
        }
      }
    }
  }
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t ch = 0; ch < n_vir; ++ch) {
      const std::size_t kc = k * n_vir + ch;
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t jb = j * n_vir + b;
          const std::size_t idx = ((k * n_vir + b) * n_vir + ch) * n_occ + j;
          w1_kcjb[kc * ov + jb] = c.w1[idx];
          w2_kcjb[kc * ov + jb] = c.w2[idx];
        }
      }
    }
  }
  std::vector<double> ring1(ov * ov, 0.0), ring2(ov * ov, 0.0);
  tensor::cpu_gemm('N', 'N', ov, ov, ov, u2_iakc.data(), w1_kcjb.data(), ring1.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', ov, ov, ov, t2_iakc.data(), w2_kcjb.data(), ring1.data(), -1.0, 1.0,
                   plan);
  tensor::cpu_gemm('N', 'N', ov, ov, ov, t2_jakc.data(), w2_kcjb.data(), ring2.data(), -1.0, 0.0,
                   plan);

  std::vector<double> r2_half(oo * vv, 0.0);
  for (std::size_t ij = 0; ij < oo; ++ij) {
    tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, c.f_vv.data(), t2.data() + ij * vv,
                     r2_half.data() + ij * vv, 1.0, 0.0, plan);
  }
  tensor::cpu_gemm('T', 'N', n_occ, n_occ * vv, n_occ, c.f_oo.data(), t2.data(), r2_half.data(),
                   -1.0, 1.0, plan);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      double* rh = r2_half.data() + (i * n_occ + j) * vv;
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double* r1_row = ring1.data() + (i * n_vir + a) * ov + j * n_vir;
        const double* r2_row = ring2.data() + (j * n_vir + a) * ov + i * n_vir;
        double* rh_a = rh + a * n_vir;
        for (std::size_t b = 0; b < n_vir; ++b) {
          rh_a[b] += r1_row[b] + r2_row[b];
        }
      }
    }
  }
  tensor::cpu_gemm('T', 'N', oo, vv, oo, c.w_oooo.data(), t2.data(), c.r2.data(), 1.0, 1.0, plan);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
          const std::size_t jiba = (j * n_occ + i) * vv + b * n_vir + a;
          c.r2[ijab] +=
              c.g_vovo[(a * n_occ + i) * ov + (b * n_occ + j)] + r2_half[ijab] + r2_half[jiba];
        }
      }
    }
  }
  return c;
}

// Exact reverse-mode AD of eval_t1_dressed_ccsd_residual using closed-shell BLAS DGEMM.
CcsdResidualVjpResult vjp_t1_dressed_ccsd_residual(
    std::size_t n_occ, std::size_t n_vir, std::size_t n_aux, std::size_t ladder_aux_tile,
    const std::vector<double>& t2, const std::vector<double>& b_loc, const CcsdResidualCache& c,
    const std::vector<double>& bar_r1, const std::vector<double>& bar_r2, bool need_integral_vjp,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  CcsdResidualVjpResult out;
  out.bar_t1.assign(ov, 0.0);
  out.bar_t2.assign(oo * vv, 0.0);

  std::vector<double> bar_u2(oo * vv, 0.0);
  std::vector<double> bar_f_t(n_mo * n_mo, 0.0);
  std::vector<double> bar_g_ovov(ov * ov, 0.0);
  std::vector<double> bar_g_vovo(ov * ov, 0.0);
  std::vector<double> bar_g_voov(ov * ov, 0.0);
  std::vector<double> bar_g_vvoo(vv * oo, 0.0);
  std::vector<double> bar_g_oooo(oo * oo, 0.0);
  std::vector<double> bar_g_ooov(oo * ov, 0.0);
  std::vector<double> bar_bt_ov(n_aux * ov, 0.0);

  // Step 10 pullback: R2[i,j,a,b] = g_vovo + ladder + W_oooo*t2 + r2_half + r2_half^T.
  std::vector<double> bh(oo * vv, 0.0);
  std::vector<double> bar_w_oooo(oo * oo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
          const std::size_t jiba = (j * n_occ + i) * vv + b * n_vir + a;
          const double br = bar_r2[ijab];
          bar_g_vovo[(a * n_occ + i) * ov + (b * n_occ + j)] += br;
          bh[ijab] = br + bar_r2[jiba];
        }
      }
    }
  }
  // Vectorized O^4 V^2 pullbacks: bar_w_oooo = t2 @ bar_r2^T, bar_t2 += w_oooo @ bar_r2.
  tensor::cpu_gemm('N', 'T', oo, oo, vv, t2.data(), bar_r2.data(), bar_w_oooo.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', oo, vv, oo, c.w_oooo.data(), bar_r2.data(), out.bar_t2.data(), 1.0,
                   1.0, plan);

  // 4-virtual DF ladder exact reverse-mode VJP via closed-shell BLAS DGEMM (ZERO O(V^4) ERI!).
  // Primal: L = sum_{P, ij, a, b, c, d} bar_r2[ij, a, b] * bp[a, c] * t2[ij, c, d] * bp[b, d].
  (void)ladder_aux_tile;
  std::vector<double> bar_bt_vv(n_aux * vv, 0.0);
  {
    // Closed-shell pair symmetry t2[i,j,a,b] == t2[j,i,b,a] and bar_r2[i,j,a,b] == bar_r2[j,i,b,a]
    // makes the second B^P factor pullback identically equal to the first (summed over all i, j),
    // eliminating 2 of the 5 O(N_aux O^2 V^3) ladder GEMMs with zero approximation.
    bool pair_symmetric = true;
    for (std::size_t i = 0; i < n_occ && pair_symmetric; ++i) {
      for (std::size_t j = i; j < n_occ && pair_symmetric; ++j) {
        for (std::size_t a = 0; a < n_vir && pair_symmetric; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
            const std::size_t jiba = (j * n_occ + i) * vv + b * n_vir + a;
            if (std::abs(t2[ijab] - t2[jiba]) > 1.0e-13 * (1.0 + std::abs(t2[ijab])) ||
                std::abs(bar_r2[ijab] - bar_r2[jiba]) > 1.0e-13 * (1.0 + std::abs(bar_r2[ijab]))) {
              pair_symmetric = false;
              break;
            }
          }
        }
      }
    }
    if (pair_symmetric) {
      // Closed-shell pair symmetry t2[i,j,a,b] == t2[j,i,b,a] and bar_r2[i,j,a,b] ==
      // bar_r2[j,i,b,a] makes the second B^P factor pullback identically equal to the first
      // (summed over all i, j), while bar_t2 only needs the upper-triangular oo_tri pairs i <= j.
      // When fewer FLOPs and within the 64 MiB host scratch cap, use the bounded a-tile V_abcd
      // pullback (zero O(V^4) allocation).
      const std::size_t oo_tri = n_occ * (n_occ + 1) / 2;
      constexpr std::size_t kLadderVjpHostCapBytes = 64ULL << 20;
      constexpr std::size_t kMaxTileA = 16;
      std::size_t tiled_max_ba = 0;
      if (n_vir > 0 && oo_tri > 0 && n_aux > 0 &&
          n_vir * (2 * n_aux + oo + oo_tri) < n_aux * (2 * oo + oo_tri)) {
        const std::size_t fixed_bytes = (2 * oo + oo_tri) * vv * sizeof(double);
        const std::size_t bytes_per_a =
            (2 * n_aux * n_vir + 2 * n_vir * vv + n_vir * (oo + oo_tri)) * sizeof(double);
        if (bytes_per_a > 0 && kLadderVjpHostCapBytes > fixed_bytes) {
          tiled_max_ba = std::min<std::size_t>(
              kMaxTileA, std::min(n_vir, (kLadderVjpHostCapBytes - fixed_bytes) / bytes_per_a));
        }
      }
      if (tiled_max_ba > 0) {
        std::vector<double> t2_cd_all(vv * oo, 0.0);
        std::vector<double> br_ab_all(vv * oo, 0.0);
        std::vector<double> bt2_cd_t(vv * oo_tri, 0.0);
        for (std::size_t ij = 0; ij < oo; ++ij) {
          const double* tij = t2.data() + ij * vv;
          const double* brij = bar_r2.data() + ij * vv;
          for (std::size_t cd = 0; cd < vv; ++cd) {
            t2_cd_all[cd * oo + ij] = tij[cd];
            br_ab_all[cd * oo + ij] = brij[cd];
          }
        }
        const std::size_t max_ba = tiled_max_ba;
        std::vector<double> bt_tile(n_aux * max_ba * n_vir, 0.0);
        std::vector<double> bar_bt_tile(n_aux * max_ba * n_vir, 0.0);
        std::vector<double> v_ac_bd(max_ba * n_vir * vv, 0.0);
        std::vector<double> v_ab_cd(max_ba * n_vir * vv, 0.0);
        std::vector<double> br_tile_tri(max_ba * n_vir * oo_tri, 0.0);
        for (std::size_t a0 = 0; a0 < n_vir; a0 += max_ba) {
          const std::size_t ba = std::min(max_ba, n_vir - a0);
          const std::size_t bav = ba * n_vir;
          for (std::size_t p = 0; p < n_aux; ++p) {
            std::copy_n(c.bt_vv.data() + p * vv + a0 * n_vir, bav, bt_tile.data() + p * bav);
          }
          // 1. V[da, c, b, d] = sum_P bt_vv[P, da, c] * bt_vv[P, b, d], permute -> V_ab_cd.
          tensor::cpu_gemm('T', 'N', bav, vv, n_aux, bt_tile.data(), c.bt_vv.data(), v_ac_bd.data(),
                           1.0, 0.0, plan);
          for (std::size_t da = 0; da < ba; ++da) {
            for (std::size_t ch = 0; ch < n_vir; ++ch) {
              const double* src_ac = v_ac_bd.data() + (da * n_vir + ch) * vv;
              for (std::size_t b = 0; b < n_vir; ++b) {
                std::copy_n(src_ac + b * n_vir, n_vir,
                            v_ab_cd.data() + (da * n_vir + b) * vv + ch * n_vir);
              }
            }
          }
          // 2. Gather upper-triangular bar_r2 tile [bav, oo_tri] and contract into bt2_cd_t.
          for (std::size_t da = 0; da < ba; ++da) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ab = (a0 + da) * n_vir + b;
              const double* src = br_ab_all.data() + ab * oo;
              double* dst = br_tile_tri.data() + (da * n_vir + b) * oo_tri;
              std::size_t t = 0;
              for (std::size_t i = 0; i < n_occ; ++i) {
                for (std::size_t j = i; j < n_occ; ++j, ++t) {
                  dst[t] = src[i * n_occ + j];
                }
              }
            }
          }
          tensor::cpu_gemm('T', 'N', vv, oo_tri, bav, v_ab_cd.data(), br_tile_tri.data(),
                           bt2_cd_t.data(), 1.0, 1.0, plan);
          // 3. Full-oo bar_V[da, b, c, d] = sum_{i,j} bar_r2[i,j,a,b] * t2[i,j,c,d], which
          //    satisfies exact symmetry bar_V[a,c,b,d] == bar_V[b,d,a,c] under pair symmetry!
          const double* br_tile_all = br_ab_all.data() + a0 * n_vir * oo;
          tensor::cpu_gemm('N', 'T', bav, vv, oo, br_tile_all, t2_cd_all.data(), v_ab_cd.data(),
                           1.0, 0.0, plan);
          for (std::size_t da = 0; da < ba; ++da) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double* src_ab = v_ab_cd.data() + (da * n_vir + b) * vv;
              for (std::size_t ch = 0; ch < n_vir; ++ch) {
                std::copy_n(src_ab + ch * n_vir, n_vir,
                            v_ac_bd.data() + (da * n_vir + ch) * vv + b * n_vir);
              }
            }
          }
          tensor::cpu_gemm('N', 'T', n_aux, bav, vv, c.bt_vv.data(), v_ac_bd.data(),
                           bar_bt_tile.data(), 2.0, 0.0, plan);
          for (std::size_t p = 0; p < n_aux; ++p) {
            double* dst = bar_bt_vv.data() + p * vv + a0 * n_vir;
            const double* src = bar_bt_tile.data() + p * bav;
            for (std::size_t k = 0; k < bav; ++k) dst[k] += src[k];
          }
        }
        std::size_t tri = 0;
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = i; j < n_occ; ++j, ++tri) {
            double* bt_ij = out.bar_t2.data() + (i * n_occ + j) * vv;
            if (i == j) {
              for (std::size_t cd = 0; cd < vv; ++cd) bt_ij[cd] += bt2_cd_t[cd * oo_tri + tri];
            } else {
              double* bt_ji = out.bar_t2.data() + (j * n_occ + i) * vv;
              for (std::size_t ch = 0; ch < n_vir; ++ch) {
                for (std::size_t d = 0; d < n_vir; ++d) {
                  const double val = bt2_cd_t[(ch * n_vir + d) * oo_tri + tri];
                  bt_ij[ch * n_vir + d] += val;
                  bt_ji[d * n_vir + ch] += val;
                }
              }
            }
          }
        }
        work_acc += vv * vv * (2 * n_aux + oo + oo_tri);
      } else {
        std::vector<double> t2_c_ijd(n_vir * oo * n_vir, 0.0);
        for (std::size_t ij = 0; ij < oo; ++ij) {
          const double* tij = t2.data() + ij * vv;
          for (std::size_t ch = 0; ch < n_vir; ++ch) {
            std::copy_n(tij + ch * n_vir, n_vir, t2_c_ijd.data() + (ch * oo + ij) * n_vir);
          }
        }
        std::vector<double> bar_x_ija_d(oo * vv, 0.0);
        std::vector<double> bar_x_a_ijd(n_vir * oo * n_vir, 0.0);
        std::vector<double> bar_x_a_trid(n_vir * oo_tri * n_vir, 0.0);
        std::vector<double> tmp_c_trid(n_vir * oo_tri * n_vir, 0.0);
        for (std::size_t p = 0; p < n_aux; ++p) {
          const double* bp = c.bt_vv.data() + p * vv;
          double* bar_bp = bar_bt_vv.data() + p * vv;
          // 1. bar_x[ij, a, d] = sum_b bar_r2[ij, a, b] * bp[b, d].
          tensor::cpu_gemm('N', 'N', oo * n_vir, n_vir, n_vir, bar_r2.data(), bp,
                           bar_x_ija_d.data(), 1.0, 0.0, plan);
          std::size_t tri = 0;
          for (std::size_t i = 0; i < n_occ; ++i) {
            for (std::size_t j = 0; j < n_occ; ++j) {
              const std::size_t ij = i * n_occ + j;
              for (std::size_t a = 0; a < n_vir; ++a) {
                const double* src = bar_x_ija_d.data() + (ij * n_vir + a) * n_vir;
                std::copy_n(src, n_vir, bar_x_a_ijd.data() + (a * oo + ij) * n_vir);
                if (i <= j) {
                  std::copy_n(src, n_vir, bar_x_a_trid.data() + (a * oo_tri + tri) * n_vir);
                }
              }
              if (i <= j) ++tri;
            }
          }
          // 2. bar_bp[a, c] += 2 * sum_{ij, d} bar_x[a, ij, d] * t2[c, ij, d].
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, oo * n_vir, bar_x_a_ijd.data(), t2_c_ijd.data(),
                           bar_bp, 2.0, 1.0, plan);
          // 3. bar_t2[c, tri, d] += sum_a bp[a, c] * bar_x[a, tri, d] (scatter to (i,j) and (j,i)).
          tensor::cpu_gemm('T', 'N', n_vir, oo_tri * n_vir, n_vir, bp, bar_x_a_trid.data(),
                           tmp_c_trid.data(), 1.0, 0.0, plan);
          tri = 0;
          for (std::size_t i = 0; i < n_occ; ++i) {
            for (std::size_t j = i; j < n_occ; ++j, ++tri) {
              double* bt_ij = out.bar_t2.data() + (i * n_occ + j) * vv;
              if (i == j) {
                for (std::size_t ch = 0; ch < n_vir; ++ch) {
                  const double* src = tmp_c_trid.data() + (ch * oo_tri + tri) * n_vir;
                  for (std::size_t d = 0; d < n_vir; ++d) bt_ij[ch * n_vir + d] += src[d];
                }
              } else {
                double* bt_ji = out.bar_t2.data() + (j * n_occ + i) * vv;
                for (std::size_t ch = 0; ch < n_vir; ++ch) {
                  const double* src = tmp_c_trid.data() + (ch * oo_tri + tri) * n_vir;
                  for (std::size_t d = 0; d < n_vir; ++d) {
                    bt_ij[ch * n_vir + d] += src[d];
                    bt_ji[d * n_vir + ch] += src[d];
                  }
                }
              }
            }
          }
        }
        work_acc += n_aux * (2 * oo + oo_tri) * n_vir * n_vir * n_vir;
      }
    } else {
      std::vector<double> t2_c_ijd(n_vir * oo * n_vir, 0.0);
      std::vector<double> br_b_ija(n_vir * oo * n_vir, 0.0);
      for (std::size_t ij = 0; ij < oo; ++ij) {
        const double* tij = t2.data() + ij * vv;
        for (std::size_t ch = 0; ch < n_vir; ++ch) {
          std::copy_n(tij + ch * n_vir, n_vir, t2_c_ijd.data() + (ch * oo + ij) * n_vir);
        }
        const double* brij = bar_r2.data() + ij * vv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            br_b_ija[(b * oo + ij) * n_vir + a] = brij[a * n_vir + b];
          }
        }
      }
      std::vector<double> bar_x_ija_d(oo * vv, 0.0);
      std::vector<double> bar_x_a_ijd(n_vir * oo * n_vir, 0.0);
      std::vector<double> tmp_c_ijd(n_vir * oo * n_vir, 0.0);
      std::vector<double> x_a_ijd(n_vir * oo * n_vir, 0.0);
      std::vector<double> x_ija_d(oo * vv, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        const double* bp = c.bt_vv.data() + p * vv;
        double* bar_bp = bar_bt_vv.data() + p * vv;
        tensor::cpu_gemm('N', 'N', oo * n_vir, n_vir, n_vir, bar_r2.data(), bp, bar_x_ija_d.data(),
                         1.0, 0.0, plan);
        for (std::size_t ij = 0; ij < oo; ++ij) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            std::copy_n(bar_x_ija_d.data() + (ij * n_vir + a) * n_vir, n_vir,
                        bar_x_a_ijd.data() + (a * oo + ij) * n_vir);
          }
        }
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, oo * n_vir, bar_x_a_ijd.data(), t2_c_ijd.data(),
                         bar_bp, 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, oo * n_vir, n_vir, bp, bar_x_a_ijd.data(),
                         tmp_c_ijd.data(), 1.0, 0.0, plan);
        for (std::size_t ij = 0; ij < oo; ++ij) {
          double* btij = out.bar_t2.data() + ij * vv;
          for (std::size_t ch = 0; ch < n_vir; ++ch) {
            const double* src = tmp_c_ijd.data() + (ch * oo + ij) * n_vir;
            for (std::size_t d = 0; d < n_vir; ++d) {
              btij[ch * n_vir + d] += src[d];
            }
          }
        }
        tensor::cpu_gemm('N', 'N', n_vir, oo * n_vir, n_vir, bp, t2_c_ijd.data(), x_a_ijd.data(),
                         1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t ij = 0; ij < oo; ++ij) {
            std::copy_n(x_a_ijd.data() + (a * oo + ij) * n_vir, n_vir,
                        x_ija_d.data() + (ij * n_vir + a) * n_vir);
          }
        }
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, oo * n_vir, br_b_ija.data(), x_ija_d.data(),
                         bar_bp, 1.0, 1.0, plan);
      }
      work_acc += 5 * n_aux * oo * n_vir * n_vir * n_vir;
    }
  }

  // Step 9 pullback: R2_half (vectorized via BLAS DGEMM).
  std::vector<double> bar_f_vv(vv, 0.0);
  std::vector<double> bar_f_oo(oo, 0.0);
  std::vector<double> bar_w1(ov * ov, 0.0);
  std::vector<double> bar_w2(ov * ov, 0.0);
  for (std::size_t ij = 0; ij < oo; ++ij) {
    tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, bh.data() + ij * vv, t2.data() + ij * vv,
                     bar_f_vv.data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, c.f_vv.data(), bh.data() + ij * vv,
                     out.bar_t2.data() + ij * vv, 1.0, 1.0, plan);
  }
  tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ * vv, t2.data(), bh.data(), bar_f_oo.data(), -1.0,
                   1.0, plan);
  tensor::cpu_gemm('N', 'N', n_occ, n_occ * vv, n_occ, c.f_oo.data(), bh.data(), out.bar_t2.data(),
                   -1.0, 1.0, plan);
  // Vectorized O^3 V^3 ring VJP via ov x ov BLAS DGEMM (exact transpose of primal ring1/ring2).
  {
    std::vector<double> u2_iakc(ov * ov, 0.0), t2_iakc(ov * ov, 0.0), t2_jakc(ov * ov, 0.0);
    std::vector<double> w1_kcjb(ov * ov, 0.0), w2_kcjb(ov * ov, 0.0);
    std::vector<double> bh_iajb(ov * ov, 0.0), bh_jaib(ov * ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        const std::size_t ia = i * n_vir + a;
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t jb = j * n_vir + b;
            bh_iajb[ia * ov + jb] = bh[(i * n_occ + j) * vv + a * n_vir + b];
            bh_jaib[(j * n_vir + a) * ov + (i * n_vir + b)] =
                bh[(i * n_occ + j) * vv + a * n_vir + b];
          }
        }
        for (std::size_t k = 0; k < n_occ; ++k) {
          for (std::size_t ch = 0; ch < n_vir; ++ch) {
            const std::size_t kc = k * n_vir + ch;
            u2_iakc[ia * ov + kc] = c.u2[(i * n_occ + k) * vv + a * n_vir + ch];
            t2_iakc[ia * ov + kc] = t2[(i * n_occ + k) * vv + a * n_vir + ch];
            t2_jakc[ia * ov + kc] = t2[(k * n_occ + i) * vv + a * n_vir + ch];
          }
        }
      }
    }
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        const std::size_t kc = k * n_vir + ch;
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t jb = j * n_vir + b;
            const std::size_t idx = ((k * n_vir + b) * n_vir + ch) * n_occ + j;
            w1_kcjb[kc * ov + jb] = c.w1[idx];
            w2_kcjb[kc * ov + jb] = c.w2[idx];
          }
        }
      }
    }
    std::vector<double> bw1_kcjb(ov * ov, 0.0), bw2_kcjb(ov * ov, 0.0);
    std::vector<double> bu2_iakc(ov * ov, 0.0), bt2_iakc(ov * ov, 0.0), bt2_jakc(ov * ov, 0.0);
    tensor::cpu_gemm('T', 'N', ov, ov, ov, u2_iakc.data(), bh_iajb.data(), bw1_kcjb.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', ov, ov, ov, bh_iajb.data(), w1_kcjb.data(), bu2_iakc.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', ov, ov, ov, t2_iakc.data(), bh_iajb.data(), bw2_kcjb.data(), -1.0,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', ov, ov, ov, t2_jakc.data(), bh_jaib.data(), bw2_kcjb.data(), -1.0,
                     1.0, plan);
    tensor::cpu_gemm('N', 'T', ov, ov, ov, bh_iajb.data(), w2_kcjb.data(), bt2_iakc.data(), -1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', ov, ov, ov, bh_jaib.data(), w2_kcjb.data(), bt2_jakc.data(), -1.0,
                     0.0, plan);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        const std::size_t kc = k * n_vir + ch;
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t jb = j * n_vir + b;
            const std::size_t idx = ((k * n_vir + b) * n_vir + ch) * n_occ + j;
            bar_w1[idx] += bw1_kcjb[kc * ov + jb];
            bar_w2[idx] += bw2_kcjb[kc * ov + jb];
          }
        }
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        const std::size_t ia = i * n_vir + a;
        for (std::size_t k = 0; k < n_occ; ++k) {
          for (std::size_t ch = 0; ch < n_vir; ++ch) {
            const std::size_t kc = k * n_vir + ch;
            bar_u2[(i * n_occ + k) * vv + a * n_vir + ch] += bu2_iakc[ia * ov + kc];
            out.bar_t2[(i * n_occ + k) * vv + a * n_vir + ch] += bt2_iakc[ia * ov + kc];
            out.bar_t2[(k * n_occ + i) * vv + a * n_vir + ch] += bt2_jakc[ia * ov + kc];
          }
        }
      }
    }
  }

  // Step 8 pullback: F_vv (BLAS O^2 V^3), F_oo, W_oooo (BLAS O^4 V^2), W1, W2.
  {
    std::vector<double> u2_a_kld(n_vir * oo * n_vir, 0.0);
    std::vector<double> g_c_kld(n_vir * oo * n_vir, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        const std::size_t kl = k * n_occ + l;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            u2_a_kld[(a * oo + kl) * n_vir + d] = c.u2[kl * vv + a * n_vir + d];
            g_c_kld[(a * oo + kl) * n_vir + d] = c.g_ovov[(k * n_vir + a) * ov + (l * n_vir + d)];
          }
        }
      }
    }
    std::vector<double> bg_c_kld(n_vir * oo * n_vir, 0.0);
    std::vector<double> bu2_a_kld(n_vir * oo * n_vir, 0.0);
    tensor::cpu_gemm('T', 'N', n_vir, oo * n_vir, n_vir, bar_f_vv.data(), u2_a_kld.data(),
                     bg_c_kld.data(), -1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_vir, oo * n_vir, n_vir, bar_f_vv.data(), g_c_kld.data(),
                     bu2_a_kld.data(), -1.0, 0.0, plan);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        bar_f_t[(n_occ + a) * n_mo + (n_occ + ch)] += bar_f_vv[a * n_vir + ch];
      }
    }
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        const std::size_t kl = k * n_occ + l;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            bar_g_ovov[(k * n_vir + a) * ov + (l * n_vir + d)] +=
                bg_c_kld[(a * oo + kl) * n_vir + d];
            bar_u2[kl * vv + a * n_vir + d] += bu2_a_kld[(a * oo + kl) * n_vir + d];
          }
        }
      }
    }
  }
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double bf = bar_f_oo[k * n_occ + i];
      bar_f_t[k * n_mo + i] += bf;
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t ch = 0; ch < n_vir; ++ch) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            bar_g_ovov[(k * n_vir + ch) * ov + (l * n_vir + d)] +=
                bf * c.u2[(i * n_occ + l) * vv + ch * n_vir + d];
            bar_u2[(i * n_occ + l) * vv + ch * n_vir + d] +=
                c.g_ovov[(k * n_vir + ch) * ov + (l * n_vir + d)] * bf;
          }
        }
      }
    }
  }
  {
    std::vector<double> g_kl_cd(oo * vv, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        const std::size_t kl = k * n_occ + l;
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            bar_g_oooo[(k * n_occ + i) * oo + (l * n_occ + j)] +=
                bar_w_oooo[kl * oo + (i * n_occ + j)];
          }
        }
        for (std::size_t ch = 0; ch < n_vir; ++ch) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            g_kl_cd[kl * vv + ch * n_vir + d] = c.g_ovov[(k * n_vir + ch) * ov + (l * n_vir + d)];
          }
        }
      }
    }
    std::vector<double> bg_kl_cd(oo * vv, 0.0);
    tensor::cpu_gemm('N', 'N', oo, vv, oo, bar_w_oooo.data(), t2.data(), bg_kl_cd.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', oo, vv, oo, bar_w_oooo.data(), g_kl_cd.data(), out.bar_t2.data(),
                     1.0, 1.0, plan);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        const std::size_t kl = k * n_occ + l;
        for (std::size_t ch = 0; ch < n_vir; ++ch) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            bar_g_ovov[(k * n_vir + ch) * ov + (l * n_vir + d)] +=
                bg_kl_cd[kl * vv + ch * n_vir + d];
          }
        }
      }
    }
  }
  // Vectorized O^3 V^3 W1/W2 VJP via ov x ov BLAS DGEMM (exact transpose of primal W1/W2).
  {
    std::vector<double> bw1_kcjb(ov * ov, 0.0), bw2_kcjb(ov * ov, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t ch = 0; ch < n_vir; ++ch) {
          const std::size_t kc = k * n_vir + ch;
          for (std::size_t j = 0; j < n_occ; ++j) {
            const std::size_t jb = j * n_vir + b;
            const std::size_t idx = ((k * n_vir + b) * n_vir + ch) * n_occ + j;
            const double bw1 = bar_w1[idx];
            const double bw2 = bar_w2[idx];
            bar_g_voov[(b * n_occ + j) * ov + kc] += bw1;
            bar_g_vvoo[(b * n_vir + ch) * oo + (k * n_occ + j)] += bw2;
            bw1_kcjb[kc * ov + jb] = bw1;
            bw2_kcjb[kc * ov + jb] = bw2;
          }
        }
      }
    }
    std::vector<double> g_ex(ov * ov, 0.0), g_coul_half_ex(ov * ov, 0.0);
    std::vector<double> t_jlbd(ov * ov, 0.0), t_ljbd(ov * ov, 0.0), t_comb(ov * ov, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        const std::size_t kc = k * n_vir + ch;
        for (std::size_t l = 0; l < n_occ; ++l) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            const std::size_t ld = l * n_vir + d;
            const double gc = c.g_ovov[kc * ov + ld];
            const double ge = c.g_ovov[(k * n_vir + d) * ov + (l * n_vir + ch)];
            g_ex[kc * ov + ld] = ge;
            g_coul_half_ex[kc * ov + ld] = gc - 0.5 * ge;
          }
        }
      }
    }
    for (std::size_t l = 0; l < n_occ; ++l) {
      for (std::size_t d = 0; d < n_vir; ++d) {
        const std::size_t ld = l * n_vir + d;
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t jb = j * n_vir + b;
            const double tj = t2[(j * n_occ + l) * vv + b * n_vir + d];
            const double tl = t2[(l * n_occ + j) * vv + b * n_vir + d];
            t_jlbd[ld * ov + jb] = tj;
            t_ljbd[ld * ov + jb] = tl;
            t_comb[ld * ov + jb] = tj - 0.5 * tl;
          }
        }
      }
    }
    std::vector<double> bg_coul(ov * ov, 0.0), bg_ex(ov * ov, 0.0);
    std::vector<double> bt_jlbd(ov * ov, 0.0), bt_ljbd(ov * ov, 0.0);
    tensor::cpu_gemm('N', 'T', ov, ov, ov, bw1_kcjb.data(), t_comb.data(), bg_coul.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', ov, ov, ov, bw1_kcjb.data(), t_jlbd.data(), bg_ex.data(), -0.5, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', ov, ov, ov, bw2_kcjb.data(), t_ljbd.data(), bg_ex.data(), -0.5, 1.0,
                     plan);
    tensor::cpu_gemm('T', 'N', ov, ov, ov, g_coul_half_ex.data(), bw1_kcjb.data(), bt_jlbd.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', ov, ov, ov, c.g_ovov.data(), bw1_kcjb.data(), bt_ljbd.data(), -0.5,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', ov, ov, ov, g_ex.data(), bw2_kcjb.data(), bt_ljbd.data(), -0.5, 1.0,
                     plan);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t ch = 0; ch < n_vir; ++ch) {
        const std::size_t kc = k * n_vir + ch;
        for (std::size_t l = 0; l < n_occ; ++l) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            const std::size_t ld = l * n_vir + d;
            bar_g_ovov[kc * ov + ld] += bg_coul[kc * ov + ld];
            bar_g_ovov[(k * n_vir + d) * ov + (l * n_vir + ch)] += bg_ex[kc * ov + ld];
          }
        }
      }
    }
    for (std::size_t l = 0; l < n_occ; ++l) {
      for (std::size_t d = 0; d < n_vir; ++d) {
        const std::size_t ld = l * n_vir + d;
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t jb = j * n_vir + b;
            out.bar_t2[(j * n_occ + l) * vv + b * n_vir + d] += bt_jlbd[ld * ov + jb];
            out.bar_t2[(l * n_occ + j) * vv + b * n_vir + d] += bt_ljbd[ld * ov + jb];
          }
        }
      }
    }
  }

  // Step 7 pullback: R1 via factored DF contraction (directly into bar_u2, bar_bt_vv, bar_bt_ov).
  {
    std::vector<double> u2_ib_jc(ov * ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* uij = c.u2.data() + (i * n_occ + j) * vv;
        for (std::size_t b = 0; b < n_vir; ++b) {
          std::copy_n(uij + b * n_vir, n_vir, u2_ib_jc.data() + (i * n_vir + b) * ov + j * n_vir);
        }
      }
    }
    std::vector<double> x_ib_p(ov * n_aux, 0.0);
    tensor::cpu_gemm('N', 'T', ov, n_aux, ov, u2_ib_jc.data(), c.bt_ov.data(), x_ib_p.data(), 1.0,
                     0.0, plan);
    // Bound R1 pullback packing buffers (`bt_a_pb`, `bar_bt_a_pb`, `x_i_pb`, `bar_x_i_pb`) to
    // <= 16 MiB via auxiliary blocks and scatter directly into `bar_bt_vv` & `bar_x_ib_p`, using
    // zero-V^2-pack per-auxiliary GEMMs whenever a single slice would exceed 16 MiB.
    // Note: `bar_bt_vv` always feeds `out.bar_t1` via T1-dressing pullback even in Lambda iters.
    constexpr std::size_t kR1VjpPackCapBytes = 16ULL << 20;
    const std::size_t bytes_per_p = std::max<std::size_t>(1, 2 * (vv + ov) * sizeof(double));
    std::vector<double> bar_x_ib_p(ov * n_aux, 0.0);
    if (bytes_per_p <= kR1VjpPackCapBytes) {
      const std::size_t p_block = std::min(n_aux, kR1VjpPackCapBytes / bytes_per_p);
      std::vector<double> x_i_pb(n_occ * p_block * n_vir, 0.0);
      std::vector<double> bt_a_pb(n_vir * p_block * n_vir, 0.0);
      std::vector<double> bar_x_i_pb(n_occ * p_block * n_vir, 0.0);
      std::vector<double> bar_bt_a_pb(n_vir * p_block * n_vir, 0.0);
      for (std::size_t p0 = 0; p0 < n_aux; p0 += p_block) {
        const std::size_t pb = std::min(p_block, n_aux - p0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double* src = x_ib_p.data() + (i * n_vir + b) * n_aux + p0;
            for (std::size_t lp = 0; lp < pb; ++lp) {
              x_i_pb[(i * pb + lp) * n_vir + b] = src[lp];
            }
          }
        }
        for (std::size_t lp = 0; lp < pb; ++lp) {
          const std::size_t p = p0 + lp;
          for (std::size_t a = 0; a < n_vir; ++a) {
            std::copy_n(c.bt_vv.data() + (p * n_vir + a) * n_vir, n_vir,
                        bt_a_pb.data() + (a * pb + lp) * n_vir);
          }
        }
        tensor::cpu_gemm('N', 'N', n_occ, pb * n_vir, n_vir, bar_r1.data(), bt_a_pb.data(),
                         bar_x_i_pb.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, pb * n_vir, n_occ, bar_r1.data(), x_i_pb.data(),
                         bar_bt_a_pb.data(), 1.0, 0.0, plan);
        for (std::size_t lp = 0; lp < pb; ++lp) {
          const std::size_t p = p0 + lp;
          for (std::size_t a = 0; a < n_vir; ++a) {
            double* dst = bar_bt_vv.data() + (p * n_vir + a) * n_vir;
            const double* src = bar_bt_a_pb.data() + (a * pb + lp) * n_vir;
            for (std::size_t b = 0; b < n_vir; ++b) dst[b] += src[b];
          }
        }
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t lp = 0; lp < pb; ++lp) {
            const double* src = bar_x_i_pb.data() + (i * pb + lp) * n_vir;
            for (std::size_t b = 0; b < n_vir; ++b) {
              bar_x_ib_p[(i * n_vir + b) * n_aux + (p0 + lp)] = src[b];
            }
          }
        }
      }
    } else {
      // Low-scratch per-auxiliary pullback (only 2*O*V slice buffers, zero V*V pack).
      std::vector<double> x_ib_slice(ov, 0.0), bar_x_slice(ov, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t ib = 0; ib < ov; ++ib) x_ib_slice[ib] = x_ib_p[ib * n_aux + p];
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_vir, bar_r1.data(), c.bt_vv.data() + p * vv,
                         bar_x_slice.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, bar_r1.data(), x_ib_slice.data(),
                         bar_bt_vv.data() + p * vv, 1.0, 1.0, plan);
        for (std::size_t ib = 0; ib < ov; ++ib) bar_x_ib_p[ib * n_aux + p] = bar_x_slice[ib];
      }
    }
    std::vector<double> bar_u2_ib_jc(ov * ov, 0.0);
    tensor::cpu_gemm('N', 'N', ov, ov, n_aux, bar_x_ib_p.data(), c.bt_ov.data(),
                     bar_u2_ib_jc.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_aux, ov, ov, bar_x_ib_p.data(), u2_ib_jc.data(), bar_bt_ov.data(),
                     1.0, 1.0, plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        double* buij = bar_u2.data() + (i * n_occ + j) * vv;
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double* src = bar_u2_ib_jc.data() + (i * n_vir + b) * ov + j * n_vir;
          double* dst = buij + b * n_vir;
          for (std::size_t ch = 0; ch < n_vir; ++ch) dst[ch] += src[ch];
        }
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double br1 = bar_r1[i * n_vir + a];
        bar_f_t[(n_occ + a) * n_mo + i] += br1;
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bar_f_t[j * n_mo + (n_occ + b)] += br1 * c.u2[(i * n_occ + j) * vv + a * n_vir + b];
            bar_u2[(i * n_occ + j) * vv + a * n_vir + b] += br1 * c.f_t[j * n_mo + (n_occ + b)];
            for (std::size_t k = 0; k < n_occ; ++k) {
              bar_g_ooov[(k * n_occ + i) * ov + (j * n_vir + b)] -=
                  br1 * c.u2[(k * n_occ + j) * vv + a * n_vir + b];
              bar_u2[(k * n_occ + j) * vv + a * n_vir + b] -=
                  br1 * c.g_ooov[(k * n_occ + i) * ov + (j * n_vir + b)];
            }
          }
        }
      }
    }
  }

  // Step 6 pullback: u2 -> t2.
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          out.bar_t2[(i * n_occ + j) * vv + a * n_vir + b] +=
              2.0 * bar_u2[(i * n_occ + j) * vv + a * n_vir + b] -
              bar_u2[(i * n_occ + j) * vv + b * n_vir + a];
        }
      }
    }
  }

  // Step 5 pullback: g_* -> bar_bt_*.
  std::vector<double> bar_bt_oo(n_aux * oo, 0.0);
  std::vector<double> bar_bt_vo(n_aux * ov, 0.0);
  auto sym_add = [](const std::vector<double>& m, std::size_t d) {
    std::vector<double> s(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
      for (std::size_t j = 0; j < d; ++j) {
        s[i * d + j] = m[i * d + j] + m[j * d + i];
      }
    }
    return s;
  };
  const auto bg_ovov_s = sym_add(bar_g_ovov, ov);
  const auto bg_vovo_s = sym_add(bar_g_vovo, ov);
  const auto bg_oooo_s = sym_add(bar_g_oooo, oo);
  tensor::cpu_gemm('N', 'N', n_aux, ov, ov, c.bt_ov.data(), bg_ovov_s.data(), bar_bt_ov.data(), 1.0,
                   1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, ov, ov, c.bt_vo.data(), bg_vovo_s.data(), bar_bt_vo.data(), 1.0,
                   1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, oo, oo, c.bt_oo.data(), bg_oooo_s.data(), bar_bt_oo.data(), 1.0,
                   1.0, plan);
  // g_voov = bt_vo^T bt_ov
  tensor::cpu_gemm('N', 'T', n_aux, ov, ov, c.bt_ov.data(), bar_g_voov.data(), bar_bt_vo.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, ov, ov, c.bt_vo.data(), bar_g_voov.data(), bar_bt_ov.data(),
                   1.0, 1.0, plan);
  // g_vvoo = bt_vv^T bt_oo
  tensor::cpu_gemm('N', 'T', n_aux, vv, oo, c.bt_oo.data(), bar_g_vvoo.data(), bar_bt_vv.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, oo, vv, c.bt_vv.data(), bar_g_vvoo.data(), bar_bt_oo.data(),
                   1.0, 1.0, plan);
  // g_ooov = bt_oo^T bt_ov
  tensor::cpu_gemm('N', 'T', n_aux, oo, ov, c.bt_ov.data(), bar_g_ooov.data(), bar_bt_oo.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, ov, oo, c.bt_oo.data(), bar_g_ooov.data(), bar_bt_ov.data(),
                   1.0, 1.0, plan);

  std::vector<double> bar_b_t(n_aux * n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    double* bbt = bar_b_t.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        bbt[i * n_mo + j] += bar_bt_oo[(p * n_occ + i) * n_occ + j];
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        bbt[i * n_mo + (n_occ + a)] += bar_bt_ov[(p * n_occ + i) * n_vir + a];
        bbt[(n_occ + a) * n_mo + i] += bar_bt_vo[(p * n_vir + a) * n_occ + i];
      }
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        bbt[(n_occ + a) * n_mo + (n_occ + b)] += bar_bt_vv[(p * n_vir + a) * n_vir + b];
      }
    }
  }

  // Step 4 pullback: f_t -> h_eff, l_bra, l_ket, b_t.
  std::vector<double> bar_l_bra(n_mo * n_mo, 0.0);
  std::vector<double> bar_l_ket(n_mo * n_mo, 0.0);
  std::vector<double> tmp1(n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.h_eff.data(), c.l_ket.data(), tmp1.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), bar_f_t.data(), bar_l_bra.data(), 1.0,
                   1.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, c.h_eff.data(), c.l_bra.data(), tmp1.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp1.data(), bar_f_t.data(), bar_l_ket.data(), 1.0,
                   1.0, plan);

  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* btp = c.b_t.data() + p * n_mo * n_mo;
    double* bbt = bar_b_t.data() + p * n_mo * n_mo;
    double tr_oo = 0.0, tr_bar = 0.0;
    for (std::size_t k = 0; k < n_occ; ++k) {
      tr_oo += btp[k * n_mo + k];
    }
    for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) {
      tr_bar += bar_f_t[pq] * btp[pq];
      bbt[pq] += 2.0 * tr_oo * bar_f_t[pq];
    }
    for (std::size_t k = 0; k < n_occ; ++k) {
      bbt[k * n_mo + k] += 2.0 * tr_bar;
    }
    for (std::size_t r = 0; r < n_mo; ++r) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        double acc1 = 0.0, acc2 = 0.0;
        for (std::size_t s = 0; s < n_mo; ++s) {
          acc1 += bar_f_t[r * n_mo + s] * btp[k * n_mo + s];
          acc2 += bar_f_t[s * n_mo + r] * btp[s * n_mo + k];
        }
        bbt[r * n_mo + k] -= acc1;
        bbt[k * n_mo + r] -= acc2;
      }
    }
  }

  // Step 3 pullback: b_t[P] = L_bra^T b_loc[P] L_ket.
  if (need_integral_vjp) {
    out.bar_b_loc.assign(n_aux * n_mo * n_mo, 0.0);
    out.bar_f_loc.assign(n_mo * n_mo, 0.0);
  }
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* bp = b_loc.data() + p * n_mo * n_mo;
    const double* bbt = bar_b_t.data() + p * n_mo * n_mo;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp, c.l_ket.data(), tmp1.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), bbt, bar_l_bra.data(), 1.0, 1.0,
                     plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, bp, c.l_bra.data(), tmp1.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp1.data(), bbt, bar_l_ket.data(), 1.0, 1.0,
                     plan);
    if (need_integral_vjp) {
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), bbt, tmp1.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), c.l_ket.data(),
                       out.bar_b_loc.data() + p * n_mo * n_mo, 1.0, 1.0, plan);
    }
  }

  // Step 2 pullback: L_bra[i, n_occ+a] = -t1[i, a], L_ket[n_occ+a, i] = +t1[i, a].
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      out.bar_t1[i * n_vir + a] =
          -bar_l_bra[i * n_mo + (n_occ + a)] + bar_l_ket[(n_occ + a) * n_mo + i];
    }
  }

  // Step 1 pullback (when integral VJP is needed): h_eff -> f_loc and b_loc.
  if (need_integral_vjp) {
    std::vector<double> bar_h_eff(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), bar_f_t.data(), tmp1.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), c.l_ket.data(), bar_h_eff.data(), 1.0,
                     0.0, plan);
    out.bar_f_loc = bar_h_eff;
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* bp = b_loc.data() + p * n_mo * n_mo;
      double* bbl = out.bar_b_loc.data() + p * n_mo * n_mo;
      double tr_oo = 0.0, tr_bar = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) {
        tr_oo += bp[k * n_mo + k];
      }
      for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) {
        tr_bar += bar_h_eff[pq] * bp[pq];
        bbl[pq] -= 2.0 * tr_oo * bar_h_eff[pq];
      }
      for (std::size_t k = 0; k < n_occ; ++k) {
        bbl[k * n_mo + k] -= 2.0 * tr_bar;
      }
      for (std::size_t r = 0; r < n_mo; ++r) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          double acc1 = 0.0, acc2 = 0.0;
          for (std::size_t s = 0; s < n_mo; ++s) {
            acc1 += bar_h_eff[r * n_mo + s] * bp[k * n_mo + s];
            acc2 += bar_h_eff[s * n_mo + r] * bp[s * n_mo + k];
          }
          bbl[r * n_mo + k] += acc1;
          bbl[k * n_mo + r] += acc2;
        }
      }
    }
  }
  return out;
}

// Apply exact Fréchet derivative of W = f(D) to cotangent bar_W, returning symmetric bar_D.
std::vector<double> frechet_filter_vjp(const tensor::CpuSymmetricEigenResult& d_eig,
                                       const std::vector<double>& bar_w, std::size_t n_vir,
                                       double n_lo, double n_hi,
                                       const tensor::CpuLinalgPlan& plan) {
  std::vector<double> bar_w_sym(n_vir * n_vir, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      bar_w_sym[a * n_vir + b] = 0.5 * (bar_w[a * n_vir + b] + bar_w[b * n_vir + a]);
    }
  }
  std::vector<double> tmp(n_vir * n_vir, 0.0);
  std::vector<double> g_eig(n_vir * n_vir, 0.0);
  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bar_w_sym.data(), d_eig.vectors.data(),
                   tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, d_eig.vectors.data(), tmp.data(), g_eig.data(),
                   1.0, 0.0, plan);

  std::vector<double> f_vals(n_vir, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    f_vals[a] = quintic_smoothstep(d_eig.values[a], n_lo, n_hi);
  }
  // Scale the divided-difference / derivative-limit switch to the PNO window width so narrow
  // custom windows (e.g. span << 1e-11) still evaluate the exact divided difference across edges.
  const double close_tol = 1.0e-8 * (n_hi - n_lo);
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      const double na = d_eig.values[a];
      const double nb = d_eig.values[b];
      const double diff = na - nb;
      const double mult = (std::abs(diff) > close_tol)
                              ? ((f_vals[a] - f_vals[b]) / diff)
                              : quintic_smoothstep_deriv(0.5 * (na + nb), n_lo, n_hi);
      g_eig[a * n_vir + b] *= mult;
    }
  }

  std::vector<double> bar_d(n_vir * n_vir, 0.0);
  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, d_eig.vectors.data(), g_eig.data(), tmp.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), d_eig.vectors.data(), bar_d.data(),
                   1.0, 0.0, plan);
  return bar_d;
}

// Solve exact Coupled-Perturbed Pipek-Mezey Localization (CPL) and pull back into bar_c_o & bar_s.
// Given bar_u [n_occ, n_occ] (dE / dU where L = C_o * U), computes r_loc[p, q] for p > q:
//   Tr(bar_U^T U K) = sum_{p > q} ((U^T bar_U)_{p, q} - (U^T bar_U)_{q, p}) K_{p, q}
// solves H_loc * z = r_loc, and accumulates the exact Mulliken operator derivatives into
// bar_c_obs [nbf, n_mo] (columns [occ_col_offset, occ_col_offset + n_occ)) and bar_s_ao [nbf, nbf].
double pullback_cpl_pipek_mezey(const PipekMezeyResult& pm, const std::vector<double>& overlap,
                                const std::vector<double>& bar_u, const tensor::CpuLinalgPlan& plan,
                                std::vector<double>& bar_c_obs, std::size_t n_mo,
                                std::vector<double>& bar_s_ao, std::size_t occ_col_offset) {
  const std::size_t n_occ = pm.n_occ;
  const std::size_t n_ao = pm.n_ao;
  const std::size_t n_atoms = pm.n_atoms;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t npairs = n_occ * (n_occ - 1) / 2;
  if (npairs == 0) {
    return 0.0;
  }

  // Form A = U^T * bar_U and extract antisymmetric RHS r_loc[p, q] = A[p, q] - A[q, p] (p > q).
  std::vector<double> ut_baru(oo, 0.0);
  tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_occ, pm.rotation.data(), bar_u.data(), ut_baru.data(),
                   1.0, 0.0, plan);
  std::vector<std::pair<std::size_t, std::size_t>> pair_list;
  pair_list.reserve(npairs);
  std::vector<double> rhs(npairs, 0.0);
  for (std::size_t p = 1; p < n_occ; ++p) {
    for (std::size_t q = 0; q < p; ++q) {
      rhs[pair_list.size()] = ut_baru[p * n_occ + q] - ut_baru[q * n_occ + p];
      pair_list.emplace_back(p, q);
    }
  }
  double rhs_norm = 0.0;
  for (double v : rhs) {
    rhs_norm += v * v;
  }
  if (std::sqrt(rhs_norm) < 1.0e-15) {
    return 0.0;
  }

  // Assemble exact symmetric localization Hessian H_loc [npairs, npairs] by applying the
  // analytic operator H_loc(K)[p, q] to each basis rotation E^(r,s) (K_rs = +1, K_sr = -1).
  std::vector<double> h_loc(npairs * npairs, 0.0);
  std::vector<double> k_mat(oo, 0.0);
  for (std::size_t col = 0; col < npairs; ++col) {
    const auto [r, s] = pair_list[col];
    std::fill(k_mat.begin(), k_mat.end(), 0.0);
    k_mat[r * n_occ + s] = 1.0;
    k_mat[s * n_occ + r] = -1.0;

    for (std::size_t row = 0; row < npairs; ++row) {
      const auto [p, q] = pair_list[row];
      if (p != r && p != s && q != r && q != s) continue;
      double val = 0.0;
      for (std::size_t a = 0; a < n_atoms; ++a) {
        const double* qa = pm.mulliken_ops_loc.data() + a * oo;
        // (Q K - K Q)_{p, q} = Q_{p,r} K_{r,q} + Q_{p,s} K_{s,q} - K_{p,r} Q_{r,q} - K_{p,s}
        // Q_{s,q}
        double comm_pq = 0.0;
        if (q == s) comm_pq += qa[p * n_occ + r];
        if (q == r) comm_pq -= qa[p * n_occ + s];
        if (p == r) comm_pq -= qa[s * n_occ + q];
        if (p == s) comm_pq += qa[r * n_occ + q];
        // (Q K)_{p, p} = Q_{p,r} K_{r,p} + Q_{p,s} K_{s,p}
        double qk_pp = 0.0, qk_qq = 0.0;
        if (p == s) qk_pp += qa[p * n_occ + r];
        if (p == r) qk_pp -= qa[p * n_occ + s];
        if (q == s) qk_qq += qa[q * n_occ + r];
        if (q == r) qk_qq -= qa[q * n_occ + s];
        val += comm_pq * (qa[p * n_occ + p] - qa[q * n_occ + q]) +
               qa[p * n_occ + q] * 2.0 * (qk_pp - qk_qq);
      }
      h_loc[row * npairs + col] = val;
    }
  }
  for (std::size_t i = 0; i < npairs; ++i) {
    for (std::size_t j = i + 1; j < npairs; ++j) {
      const double sym = 0.5 * (h_loc[i * npairs + j] + h_loc[j * npairs + i]);
      h_loc[i * npairs + j] = sym;
      h_loc[j * npairs + i] = sym;
    }
  }

  // Solve H_loc z = rhs via symmetric eigendecomposition (handles symmetry null modes cleanly).
  const auto eig = tensor::cpu_symmetric_eigen(h_loc, npairs, plan);
  const double max_eval = eig.values.empty()
                              ? 0.0
                              : std::max(std::abs(eig.values.front()), std::abs(eig.values.back()));
  const double pinv_cut = std::max(1.0e-12, 1.0e-11 * max_eval);
  std::vector<double> z_vec(npairs, 0.0);
  for (std::size_t k = 0; k < npairs; ++k) {
    if (std::abs(eig.values[k]) <= pinv_cut) {
      continue;
    }
    double dot = 0.0;
    for (std::size_t i = 0; i < npairs; ++i) {
      dot += eig.vectors[i * npairs + k] * rhs[i];
    }
    const double coeff = dot / eig.values[k];
    for (std::size_t i = 0; i < npairs; ++i) {
      z_vec[i] += coeff * eig.vectors[i * npairs + k];
    }
  }

  // Measure CPL residual ||H_loc z - rhs||_2.
  double cpl_res_sq = 0.0;
  for (std::size_t i = 0; i < npairs; ++i) {
    double hz = 0.0;
    for (std::size_t j = 0; j < npairs; ++j) {
      hz += h_loc[i * npairs + j] * z_vec[j];
    }
    const double diff = hz - rhs[i];
    cpl_res_sq += diff * diff;
  }

  // Build antisymmetric z_mat [n_occ, n_occ] and pull back through Q^A = L^T M^A L:
  //   bar_Q^A[p, q] = -0.5 * z[p, q] * (Q^A_pp - Q^A_qq)   (p != q)
  //   bar_Q^A[p, p] = -sum_{q != p} z[p, q] * Q^A_pq.
  std::vector<double> z_mat(oo, 0.0);
  for (std::size_t idx = 0; idx < npairs; ++idx) {
    const auto [p, q] = pair_list[idx];
    z_mat[p * n_occ + q] = z_vec[idx];
    z_mat[q * n_occ + p] = -z_vec[idx];
  }

  std::vector<double> bar_l(n_ao * n_occ, 0.0);
  std::vector<double> l_barq(n_ao * n_occ, 0.0);
  std::vector<double> l_barq_lt(n_ao * n_ao, 0.0);
  std::vector<double> s_l(n_ao * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_ao, n_occ, n_ao, overlap.data(), pm.localized_occ.data(), s_l.data(),
                   1.0, 0.0, plan);

  for (std::size_t a = 0; a < n_atoms; ++a) {
    const double* qa = pm.mulliken_ops_loc.data() + a * oo;
    std::vector<double> bar_qa(oo, 0.0);
    for (std::size_t p = 0; p < n_occ; ++p) {
      double diag_acc = 0.0;
      for (std::size_t q = 0; q < n_occ; ++q) {
        if (p == q) continue;
        bar_qa[p * n_occ + q] =
            -0.5 * z_mat[p * n_occ + q] * (qa[p * n_occ + p] - qa[q * n_occ + q]);
        diag_acc -= z_mat[p * n_occ + q] * qa[p * n_occ + q];
      }
      bar_qa[p * n_occ + p] = diag_acc;
    }

    // M^A * L = 0.5 * (P_A * (S L) + S * (P_A L)) -> bar_L += 2 * M^A * L * bar_Q^A.
    std::vector<double> pa_l(n_ao * n_occ, 0.0);
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      if (pm.ao_atoms[mu] == static_cast<int>(a)) {
        std::copy_n(pm.localized_occ.data() + mu * n_occ, n_occ, pa_l.data() + mu * n_occ);
      }
    }
    std::vector<double> s_pa_l(n_ao * n_occ, 0.0);
    tensor::cpu_gemm('N', 'N', n_ao, n_occ, n_ao, overlap.data(), pa_l.data(), s_pa_l.data(), 1.0,
                     0.0, plan);
    std::vector<double> ma_l(n_ao * n_occ, 0.0);
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      const bool on_a = (pm.ao_atoms[mu] == static_cast<int>(a));
      for (std::size_t i = 0; i < n_occ; ++i) {
        ma_l[mu * n_occ + i] = 0.5 * ((on_a ? s_l[mu * n_occ + i] : 0.0) + s_pa_l[mu * n_occ + i]);
      }
    }
    tensor::cpu_gemm('N', 'N', n_ao, n_occ, n_occ, ma_l.data(), bar_qa.data(), bar_l.data(), 2.0,
                     1.0, plan);

    // bar_S += 0.5 * (P_A * (L bar_Q^A L^T) + (L bar_Q^A L^T) * P_A).
    tensor::cpu_gemm('N', 'N', n_ao, n_occ, n_occ, pm.localized_occ.data(), bar_qa.data(),
                     l_barq.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_ao, n_ao, n_occ, l_barq.data(), pm.localized_occ.data(),
                     l_barq_lt.data(), 1.0, 0.0, plan);
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      const bool mu_a = (pm.ao_atoms[mu] == static_cast<int>(a));
      for (std::size_t nu = 0; nu < n_ao; ++nu) {
        const bool nu_a = (pm.ao_atoms[nu] == static_cast<int>(a));
        if (mu_a) bar_s_ao[mu * n_ao + nu] += 0.5 * l_barq_lt[mu * n_ao + nu];
        if (nu_a) bar_s_ao[mu * n_ao + nu] += 0.5 * l_barq_lt[mu * n_ao + nu];
      }
    }
  }

  // Pull back bar_L into canonical bar_C_o = bar_L * U^T.
  std::vector<double> bar_c_o(n_ao * n_occ, 0.0);
  tensor::cpu_gemm('N', 'T', n_ao, n_occ, n_occ, bar_l.data(), pm.rotation.data(), bar_c_o.data(),
                   1.0, 0.0, plan);
  for (std::size_t mu = 0; mu < n_ao; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      bar_c_obs[mu * n_mo + (occ_col_offset + i)] += bar_c_o[mu * n_occ + i];
    }
  }
  return std::sqrt(cpl_res_sq);
}

std::vector<double> assemble_rhf_cphf_and_df_gradient(
    const SmoothDfRhfRef& ref, const std::vector<double>& bar_b_can, std::vector<double> bar_c_obs,
    const std::vector<double>& bar_eps, std::vector<double> bar_s_ao,
    const std::vector<double>& bar_j_ao_extra, const std::vector<double>& bar_3c_ao_extra,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t nbf = ref.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t n_occ = ref.n_occ;
  const std::size_t n_vir = ref.n_vir;
  const std::size_t naux = ref.naux;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t ncoord = ref.one_e.overlap_derivative.size() / nbf_sq;

  std::vector<double> grad_corr(ncoord, 0.0);

  // 1. Direct extra AO metric & 3-center adjoints (e.g. from smooth local fitting domains).
  if (!bar_j_ao_extra.empty()) {
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* dj = ref.df.metric_derivative.data() + coord * naux * naux;
      double acc = 0.0;
      for (std::size_t k = 0; k < naux * naux; ++k) acc += bar_j_ao_extra[k] * dj[k];
      grad_corr[coord] += acc;
    }
  }
  if (!bar_3c_ao_extra.empty()) {
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* d3c = ref.df.three_center_derivative.data() + coord * nbf_sq * naux;
      double acc = 0.0;
      for (std::size_t k = 0; k < nbf_sq * naux; ++k) acc += bar_3c_ao_extra[k] * d3c[k];
      grad_corr[coord] += acc;
    }
  }

  // 2. Pull back bar_b_can [naux, n_mo, n_mo] through B_can[P] = sum_Q W[P, Q] C^T (..|Q) C.
  if (!bar_b_can.empty()) {
    std::vector<double> raw_mo(naux * n_mo * n_mo, 0.0);
    std::vector<double> ao_slice(nbf_sq, 0.0), half(nbf * n_mo, 0.0);
    for (std::size_t q = 0; q < naux; ++q) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + q];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, ao_slice.data(), ref.c_mo.data(), half.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ref.c_mo.data(), half.data(),
                       raw_mo.data() + q * n_mo * n_mo, 1.0, 0.0, plan);
    }

    std::vector<double> bar_w(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'T', naux, naux, n_mo * n_mo, bar_b_can.data(), raw_mo.data(),
                     bar_w.data(), 1.0, 0.0, plan);

    std::vector<double> bar_w_sym(naux * naux, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        bar_w_sym[p * naux + q] = 0.5 * (bar_w[p * naux + q] + bar_w[q * naux + p]);
      }
    }
    std::vector<double> tmp_j(naux * naux, 0.0), g_j(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'N', naux, naux, naux, bar_w_sym.data(), ref.j_eig.vectors.data(),
                     tmp_j.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', naux, naux, naux, ref.j_eig.vectors.data(), tmp_j.data(), g_j.data(),
                     1.0, 0.0, plan);
    std::vector<bool> is_kept(naux, false);
    for (std::size_t k : ref.j_kept) is_kept[k] = true;
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = 0; q < naux; ++q) {
        const double lp = ref.j_eig.values[p];
        const double lq = ref.j_eig.values[q];
        double mult = 0.0;
        if (is_kept[p] && is_kept[q]) {
          const double sp = std::sqrt(lp);
          const double sq = std::sqrt(lq);
          mult = -1.0 / (sp * sq * (sp + sq));
        } else if (is_kept[p] && !is_kept[q]) {
          mult = (1.0 / std::sqrt(lp)) / (lp - lq);
        } else if (!is_kept[p] && is_kept[q]) {
          mult = (1.0 / std::sqrt(lq)) / (lq - lp);
        }
        g_j[p * naux + q] *= mult;
      }
    }
    std::vector<double> bar_j(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'N', naux, naux, naux, ref.j_eig.vectors.data(), g_j.data(), tmp_j.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', naux, naux, naux, tmp_j.data(), ref.j_eig.vectors.data(),
                     bar_j.data(), 1.0, 0.0, plan);
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* dj = ref.df.metric_derivative.data() + coord * naux * naux;
      double acc = 0.0;
      for (std::size_t k = 0; k < naux * naux; ++k) acc += bar_j[k] * dj[k];
      grad_corr[coord] += acc;
    }

    std::vector<double> bar_raw_mo(naux * n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', naux, n_mo * n_mo, naux, ref.w_metric.data(), bar_b_can.data(),
                     bar_raw_mo.data(), 1.0, 0.0, plan);

    std::vector<double> bar_3c_ao(nbf_sq * naux, 0.0);
    std::vector<double> ao_c(nbf * n_mo, 0.0), brm_s(n_mo * n_mo, 0.0), tmp_ao(nbf * n_mo, 0.0);
    std::vector<double> bar_ao_slice(nbf_sq, 0.0);
    for (std::size_t q = 0; q < naux; ++q) {
      const double* brm = bar_raw_mo.data() + q * n_mo * n_mo;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = ref.df.three_center[(mu * nbf + nu) * naux + q];
        }
      }
      for (std::size_t r = 0; r < n_mo; ++r) {
        for (std::size_t s = 0; s < n_mo; ++s) {
          brm_s[r * n_mo + s] = brm[r * n_mo + s] + brm[s * n_mo + r];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, ao_slice.data(), ref.c_mo.data(), ao_c.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ao_c.data(), brm_s.data(), bar_c_obs.data(), 1.0,
                       1.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ref.c_mo.data(), brm, tmp_ao.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, tmp_ao.data(), ref.c_mo.data(),
                       bar_ao_slice.data(), 1.0, 0.0, plan);
      for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
        bar_3c_ao[mn * naux + q] = bar_ao_slice[mn];
      }
    }
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* d3c = ref.df.three_center_derivative.data() + coord * nbf_sq * naux;
      double acc = 0.0;
      for (std::size_t k = 0; k < nbf_sq * naux; ++k) acc += bar_3c_ao[k] * d3c[k];
      grad_corr[coord] += acc;
    }
  }

  // 3. Closed-shell RHF CPHF Z-vector pullback from bar_c_obs + diagonal bar_eps.
  std::vector<double> l_mat(n_mo * n_mo, 0.0);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ref.c_mo.data(), bar_c_obs.data(), l_mat.data(), 1.0,
                   0.0, plan);

  std::vector<double> p_mo(n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_mo; ++p) {
    p_mo[p * n_mo + p] = bar_eps[p];
  }
  auto fill_canon = [&](std::size_t begin, std::size_t end) {
    for (std::size_t p = begin; p < end; ++p) {
      for (std::size_t q = p + 1; q < end; ++q) {
        const double anti = l_mat[p * n_mo + q] - l_mat[q * n_mo + p];
        if (std::abs(anti) > 1.0e-13) {
          const double denom = ref.eps[q] - ref.eps[p];
          if (std::abs(denom) <= 1.0e-10) {
            throw std::runtime_error(
                "near-degenerate canonical orbitals with nonzero non-invariant SmoothPno gradient");
          }
          const double val = 0.5 * anti / denom;
          p_mo[p * n_mo + q] = val;
          p_mo[q * n_mo + p] = val;
        }
      }
    }
  };
  fill_canon(0, n_occ);
  fill_canon(n_occ, n_mo);

  const auto g_p_rot = apply_rhf_fock_response_mo(ref, p_mo, plan);
  std::vector<double> rhs_vo(ov, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    const std::size_t pa = n_occ + a;
    for (std::size_t i = 0; i < n_occ; ++i) {
      rhs_vo[a * n_occ + i] =
          (l_mat[pa * n_mo + i] - l_mat[i * n_mo + pa]) + 2.0 * g_p_rot[pa * n_mo + i];
    }
  }

  std::vector<double> z_vo(ov, 0.0);
  std::vector<double> r = rhs_vo;
  std::vector<double> diag_inv(ov, 0.0), z_pre(ov, 0.0);
  double rz = 0.0;
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const std::size_t idx = a * n_occ + i;
      diag_inv[idx] = 1.0 / (ref.eps[n_occ + a] - ref.eps[i]);
      z_pre[idx] = diag_inv[idx] * r[idx];
      rz += r[idx] * z_pre[idx];
    }
  }
  std::vector<double> p_cg = z_pre;
  std::vector<double> sym_p(n_mo * n_mo, 0.0), ap(ov, 0.0);
  double rhs_norm_sq = 0.0;
  for (double v : r) rhs_norm_sq += v * v;
  const double rhs_norm = std::sqrt(rhs_norm_sq);
  const double cphf_tol = 1.0e-13 * std::max(1.0, rhs_norm);
  double cphf_res_norm = rhs_norm;
  for (std::size_t iter = 0; iter < std::max<std::size_t>(ov * 4, 96); ++iter) {
    if (cphf_res_norm < cphf_tol) break;
    std::fill(sym_p.begin(), sym_p.end(), 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        sym_p[(n_occ + a) * n_mo + i] = p_cg[a * n_occ + i];
        sym_p[i * n_mo + (n_occ + a)] = p_cg[a * n_occ + i];
      }
    }
    const auto g_sp = apply_rhf_fock_response_mo(ref, sym_p, plan);
    double pap = 0.0;
    for (std::size_t a = 0; a < n_vir; ++a) {
      const std::size_t pa = n_occ + a;
      for (std::size_t i = 0; i < n_occ; ++i) {
        const double val = (ref.eps[pa] - ref.eps[i]) * p_cg[a * n_occ + i] + g_sp[pa * n_mo + i];
        ap[a * n_occ + i] = val;
        pap += p_cg[a * n_occ + i] * val;
      }
    }
    if (!std::isfinite(pap) || std::abs(pap) < 1.0e-30) break;
    const double alpha = rz / pap;
    double rz_next = 0.0;
    double rn = 0.0;
    for (std::size_t k = 0; k < ov; ++k) {
      z_vo[k] += alpha * p_cg[k];
      r[k] -= alpha * ap[k];
      rn += r[k] * r[k];
      z_pre[k] = diag_inv[k] * r[k];
      rz_next += r[k] * z_pre[k];
    }
    cphf_res_norm = std::sqrt(rn);
    if (cphf_res_norm < cphf_tol) break;
    if (!std::isfinite(rz) || std::abs(rz) < 1.0e-30) break;
    const double beta = rz_next / rz;
    for (std::size_t k = 0; k < ov; ++k) p_cg[k] = z_pre[k] + beta * p_cg[k];
    rz = rz_next;
  }
  if (!std::isfinite(cphf_res_norm) || cphf_res_norm >= cphf_tol) {
    throw std::runtime_error("SmoothPnoCcsd CPHF Z-vector solve did not converge: residual=" +
                             std::to_string(cphf_res_norm) + " tol=" + std::to_string(cphf_tol));
  }

  for (std::size_t a = 0; a < n_vir; ++a) {
    const std::size_t pa = n_occ + a;
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double val = -0.5 * z_vo[a * n_occ + i];
      p_mo[pa * n_mo + i] = val;
      p_mo[i * n_mo + pa] = val;
    }
  }

  const auto g_p_tot = apply_rhf_fock_response_mo(ref, p_mo, plan);
  std::vector<double> bar_s_mo(n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_mo; ++p) {
    for (std::size_t q = 0; q < n_mo; ++q) {
      double val = -0.25 * (l_mat[p * n_mo + q] + l_mat[q * n_mo + p]) -
                   0.5 * (ref.eps[p] + ref.eps[q]) * p_mo[p * n_mo + q];
      if (p < n_occ && q < n_occ) {
        val -= g_p_tot[p * n_mo + q];
      } else if ((p < n_occ && q >= n_occ) || (p >= n_occ && q < n_occ)) {
        val -= 0.5 * g_p_tot[p * n_mo + q];
      }
      bar_s_mo[p * n_mo + q] = val;
    }
  }

  std::vector<double> tmp_obs(nbf * n_mo, 0.0), p_ao(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ref.c_mo.data(), p_mo.data(), tmp_obs.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, tmp_obs.data(), ref.c_mo.data(), p_ao.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ref.c_mo.data(), bar_s_mo.data(), tmp_obs.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_mo, tmp_obs.data(), ref.c_mo.data(), bar_s_ao.data(), 1.0,
                   1.0, plan);

  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    const double* ds = ref.one_e.overlap_derivative.data() + coord * nbf_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) acc += bar_s_ao[k] * ds[k];
    grad_corr[coord] += acc;
  }
  accumulate_rhf_skeleton_fock_gradient(ref, p_ao, plan, grad_corr);
  return grad_corr;
}

}  // namespace detail

using namespace detail;

std::pair<double, double> resolve_smooth_pno_window(SmoothPnoPreset preset, double custom_n_lo,
                                                    double custom_n_hi) {
  switch (preset) {
    case SmoothPnoPreset::SmoothNormal:
      return {1.0e-7, 3.33e-7};
    case SmoothPnoPreset::SmoothTight:
      return {5.0e-8, 1.0e-7};
    case SmoothPnoPreset::SmoothNormalControl:
      return {1.665e-7, 3.33e-7};
    case SmoothPnoPreset::WaterDimerDiscovery:
      return {8.0e-8, 1.2e-7};
    case SmoothPnoPreset::Custom:
      return {custom_n_lo, custom_n_hi};
  }
  throw std::invalid_argument("unknown SmoothPnoPreset");
}

double quintic_smoothstep(double n, double n_lo, double n_hi) noexcept {
  if (n <= n_lo) return 0.0;
  if (n >= n_hi) return 1.0;
  const double x = (n - n_lo) / (n_hi - n_lo);
  return x * x * x * (x * (6.0 * x - 15.0) + 10.0);
}

double quintic_smoothstep_deriv(double n, double n_lo, double n_hi) noexcept {
  if (n <= n_lo || n >= n_hi) return 0.0;
  const double inv_span = 1.0 / (n_hi - n_lo);
  const double x = (n - n_lo) * inv_span;
  const double omx = 1.0 - x;
  return 30.0 * x * x * omx * omx * inv_span;
}

PipekMezeyResult localize_pipek_mezey_mulliken(
    const core::System& system, const std::vector<double>& c_occ,
    const std::vector<double>& overlap, std::size_t n_occ, double tolerance, std::size_t max_sweeps,
    const std::vector<double>& initial_rotation, const tensor::CpuLinalgPlan& plan) {
  if (system.atoms.empty() || n_occ == 0) {
    throw std::invalid_argument("Pipek-Mezey localization requires non-empty system and n_occ > 0");
  }
  std::vector<int> ao_atoms;
  for (const auto& shell : system.shells) {
    const std::size_t cnt = shell_ao_count(shell.angular_momentum, system.basis_representation);
    for (std::size_t k = 0; k < cnt; ++k) {
      ao_atoms.push_back(static_cast<int>(shell.atom_index));
    }
  }
  const std::size_t n_ao = ao_atoms.size();
  const std::size_t n_atoms = system.atoms.size();
  if (c_occ.size() != n_ao * n_occ || overlap.size() != n_ao * n_ao) {
    throw std::invalid_argument("Pipek-Mezey input shape mismatch");
  }
  const std::size_t oo = n_occ * n_occ;

  std::vector<double> u(oo, 0.0);
  if (!initial_rotation.empty()) {
    if (initial_rotation.size() != oo) {
      throw std::invalid_argument("initial_rotation must have size n_occ * n_occ");
    }
    u = initial_rotation;
  } else {
    for (std::size_t i = 0; i < n_occ; ++i) {
      u[i * n_occ + i] = 1.0;
    }
  }

  // Build symmetrized Mulliken operators Q^A_ij = 0.5 (C_o^T (P_A S + S P_A) C_o)_ij.
  std::vector<double> sc(n_ao * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_ao, n_occ, n_ao, overlap.data(), c_occ.data(), sc.data(), 1.0, 0.0,
                   plan);
  std::vector<double> q_ops(n_atoms * oo, 0.0);
  for (std::size_t a = 0; a < n_atoms; ++a) {
    double* qa = q_ops.data() + a * oo;
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      if (ao_atoms[mu] != static_cast<int>(a)) continue;
      for (std::size_t i = 0; i < n_occ; ++i) {
        const double c_mi = c_occ[mu * n_occ + i];
        for (std::size_t j = 0; j < n_occ; ++j) {
          qa[i * n_occ + j] += c_mi * sc[mu * n_occ + j];
        }
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = i + 1; j < n_occ; ++j) {
        const double sym = 0.5 * (qa[i * n_occ + j] + qa[j * n_occ + i]);
        qa[i * n_occ + j] = sym;
        qa[j * n_occ + i] = sym;
      }
    }
    // Transform by initial rotation U^T Q^A U.
    std::vector<double> tmp(oo, 0.0);
    tensor::cpu_gemm('N', 'N', n_occ, n_occ, n_occ, qa, u.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_occ, u.data(), tmp.data(), qa, 1.0, 0.0, plan);
  }

  auto eval_objective = [&]() {
    double obj = 0.0;
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double* qa = q_ops.data() + a * oo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        obj += qa[i * n_occ + i] * qa[i * n_occ + i];
      }
    }
    return obj;
  };
  const double initial_obj = eval_objective();

  auto has_ascending_saddle = [&]() {
    for (std::size_t p = 1; p < n_occ; ++p) {
      for (std::size_t q = 0; q < p; ++q) {
        double a_val = 0.0, c_val = 0.0;
        for (std::size_t atom = 0; atom < n_atoms; ++atom) {
          const double* qa = q_ops.data() + atom * oo;
          const double d = 0.5 * (qa[p * n_occ + p] - qa[q * n_occ + q]);
          const double e = qa[p * n_occ + q];
          a_val += d * d;
          c_val += e * e;
        }
        if (c_val > a_val + tolerance) {
          return true;
        }
      }
    }
    return false;
  };

  std::size_t sweeps = 0;
  for (; sweeps < max_sweeps; ++sweeps) {
    if (pm_gradient_max(q_ops, n_atoms, n_occ) <= tolerance && !has_ascending_saddle()) {
      break;
    }
    for (std::size_t p = 1; p < n_occ; ++p) {
      for (std::size_t q = 0; q < p; ++q) {
        double a_val = 0.0, b_val = 0.0, c_val = 0.0;
        for (std::size_t atom = 0; atom < n_atoms; ++atom) {
          const double* qa = q_ops.data() + atom * oo;
          const double d = 0.5 * (qa[p * n_occ + p] - qa[q * n_occ + q]);
          const double e = qa[p * n_occ + q];
          a_val += d * d;
          b_val += d * e;
          c_val += e * e;
        }
        if (std::abs(b_val) <=
                tolerance / (8.0 * static_cast<double>(std::max<std::size_t>(1, n_occ))) &&
            a_val >= c_val) {
          continue;
        }
        const double angle = 0.25 * std::atan2(2.0 * b_val, a_val - c_val);
        const double cs = std::cos(angle);
        const double sn = std::sin(angle);
        // Right-multiply U[:, [p, q]] by [[cs, -sn], [sn, cs]].
        for (std::size_t k = 0; k < n_occ; ++k) {
          const double up = u[k * n_occ + p];
          const double uq = u[k * n_occ + q];
          u[k * n_occ + p] = cs * up + sn * uq;
          u[k * n_occ + q] = -sn * up + cs * uq;
        }
        for (std::size_t atom = 0; atom < n_atoms; ++atom) {
          double* qa = q_ops.data() + atom * oo;
          // Right-multiply columns p, q.
          for (std::size_t r = 0; r < n_occ; ++r) {
            const double qp = qa[r * n_occ + p];
            const double qq = qa[r * n_occ + q];
            qa[r * n_occ + p] = cs * qp + sn * qq;
            qa[r * n_occ + q] = -sn * qp + cs * qq;
          }
          // Left-multiply rows p, q by R^T = [[cs, sn], [-sn, cs]].
          for (std::size_t col = 0; col < n_occ; ++col) {
            const double qp = qa[p * n_occ + col];
            const double qq = qa[q * n_occ + col];
            qa[p * n_occ + col] = cs * qp + sn * qq;
            qa[q * n_occ + col] = -sn * qp + cs * qq;
          }
        }
      }
    }
  }

  const double grad_max = pm_gradient_max(q_ops, n_atoms, n_occ);
  if (grad_max > tolerance * 100.0 || has_ascending_saddle()) {
    throw std::runtime_error(
        "Pipek-Mezey localization did not converge to a local maximum: "
        "max_grad=" +
        std::to_string(grad_max));
  }

  std::vector<double> l_occ(n_ao * n_occ, 0.0);
  tensor::cpu_gemm('N', 'N', n_ao, n_occ, n_occ, c_occ.data(), u.data(), l_occ.data(), 1.0, 0.0,
                   plan);

  // Deterministic phase fixing and ordering (matches tools/generativeqc_local_cc/localization.py).
  for (std::size_t i = 0; i < n_occ; ++i) {
    std::size_t best_mu = 0;
    double best_abs = 0.0;
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      const double a = std::abs(l_occ[mu * n_occ + i]);
      if (a > best_abs) {
        best_abs = a;
        best_mu = mu;
      }
    }
    if (l_occ[best_mu * n_occ + i] < 0.0) {
      for (std::size_t k = 0; k < n_occ; ++k) u[k * n_occ + i] = -u[k * n_occ + i];
      for (std::size_t mu = 0; mu < n_ao; ++mu) l_occ[mu * n_occ + i] = -l_occ[mu * n_occ + i];
      for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        double* qa = q_ops.data() + atom * oo;
        for (std::size_t k = 0; k < n_occ; ++k) {
          if (k != i) {
            qa[k * n_occ + i] = -qa[k * n_occ + i];
            qa[i * n_occ + k] = -qa[i * n_occ + k];
          }
        }
      }
    }
  }

  std::vector<std::size_t> order(n_occ);
  std::iota(order.begin(), order.end(), 0);
  // Precompute deterministic sort keys (dominant atom + fixed-bucket populations) so the
  // std::sort comparator is guaranteed to be a strict weak ordering.
  std::vector<std::size_t> dom_atoms(n_occ, 0);
  std::vector<std::vector<long long>> pop_buckets(n_occ, std::vector<long long>(n_atoms, 0));
  for (std::size_t i = 0; i < n_occ; ++i) {
    std::size_t best = 0;
    double best_q = q_ops[0 * oo + i * n_occ + i];
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double qv = q_ops[a * oo + i * n_occ + i];
      if (qv > best_q) {
        best_q = qv;
        best = a;
      }
      const double clamped = std::isfinite(qv) ? std::clamp(qv, -1.0e6, 1.0e6) : 0.0;
      pop_buckets[i][a] = std::llround(clamped * 1.0e10);
    }
    dom_atoms[i] = best;
  }
  std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
    if (dom_atoms[lhs] != dom_atoms[rhs]) return dom_atoms[lhs] < dom_atoms[rhs];
    for (std::size_t a = 0; a < n_atoms; ++a) {
      if (pop_buckets[lhs][a] != pop_buckets[rhs][a]) {
        return pop_buckets[lhs][a] > pop_buckets[rhs][a];
      }
    }
    return lhs < rhs;
  });

  std::vector<double> u_ord(oo, 0.0), l_ord(n_ao * n_occ, 0.0), q_ord(n_atoms * oo, 0.0);
  std::vector<double> pops(n_atoms * n_occ, 0.0);
  for (std::size_t ni = 0; ni < n_occ; ++ni) {
    const std::size_t oi = order[ni];
    for (std::size_t k = 0; k < n_occ; ++k) u_ord[k * n_occ + ni] = u[k * n_occ + oi];
    for (std::size_t mu = 0; mu < n_ao; ++mu) l_ord[mu * n_occ + ni] = l_occ[mu * n_occ + oi];
    for (std::size_t a = 0; a < n_atoms; ++a) {
      pops[a * n_occ + ni] = q_ops[a * oo + oi * n_occ + oi];
      for (std::size_t nj = 0; nj < n_occ; ++nj) {
        q_ord[a * oo + ni * n_occ + nj] = q_ops[a * oo + oi * n_occ + order[nj]];
      }
    }
  }

  PipekMezeyResult out;
  out.n_ao = n_ao;
  out.n_occ = n_occ;
  out.n_atoms = n_atoms;
  out.ao_atoms = std::move(ao_atoms);
  out.rotation = std::move(u_ord);
  out.localized_occ = std::move(l_ord);
  out.populations = std::move(pops);
  out.mulliken_ops_loc = std::move(q_ord);
  out.initial_objective = initial_obj;
  out.objective = eval_objective();
  out.gradient_max = grad_max;
  out.sweeps = sweeps;
  return out;
}

SmoothPnoCcsdResult compute_smooth_pno_ccsd_cpu(const core::System& obs_system,
                                                const core::System& df_aux_system,
                                                const SmoothPnoCcsdOptions& options) {
  const auto [n_lo, n_hi] = resolve_smooth_pno_window(options.preset, options.n_lo, options.n_hi);
  if (options.mode == SmoothPnoMode::SmoothQuintic &&
      (!std::isfinite(n_lo) || !std::isfinite(n_hi) || n_hi <= n_lo)) {
    throw std::invalid_argument("SmoothQuintic requires finite n_lo < n_hi");
  }
  if (!std::isfinite(options.kappa) || options.kappa <= 0.0) {
    throw std::invalid_argument("SmoothPnoCcsd requires finite positive kappa");
  }
  if (options.n_frozen_core != 0) {
    throw std::invalid_argument(
        "compute_smooth_pno_ccsd_cpu does not support nonzero n_frozen_core "
        "(use compute_smooth_spatial_dlpno_cpu or execute_smooth_dlpno_focal_cpu for frozen core)");
  }
  if (options.compute_forces && (options.mode == SmoothPnoMode::HardPnoMp2Recovery ||
                                 options.mode == SmoothPnoMode::StepWeight)) {
    throw std::invalid_argument(
        "analytic nuclear forces require SmoothQuintic or FullCanonical mode");
  }

  const auto& plan = options.linalg_plan;
  ScopedSmoothPlan scoped_plan(plan);
  std::size_t total_work = 0;

  // 1. Converge closed-shell DF-RHF reference.
  const auto ref = run_df_rhf_ref(obs_system, df_aux_system, options.compute_forces, options);
  const std::size_t nbf = ref.nbf;
  const std::size_t n_mo = ref.n_mo;
  const std::size_t n_occ = ref.n_occ;
  const std::size_t n_vir = ref.n_vir;
  const std::size_t naux = ref.naux;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  // 2. Occupied orbital localization (Pipek-Mezey Mulliken, or identity if
  // localize_occupied=false).
  std::vector<double> c_occ_can(nbf * n_occ, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ_can[mu * n_occ + i] = ref.c_mo[mu * n_mo + i];
    }
  }
  PipekMezeyResult pm{};
  std::vector<double> u_loc(oo, 0.0);
  const bool do_localize = options.localize_occupied;
  if (do_localize) {
    pm = localize_pipek_mezey_mulliken(
        obs_system, c_occ_can, ref.one_e.overlap, n_occ, options.localization_tolerance,
        options.localization_max_sweeps, options.initial_localization_rotation, plan);
    u_loc = pm.rotation;
  } else {
    for (std::size_t i = 0; i < n_occ; ++i) {
      u_loc[i * n_occ + i] = 1.0;
    }
  }

  // Build full orbital rotation R_mo = blockdiag(U, I_vir) and localized b_loc, f_loc.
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
        acc += u_loc[k * n_occ + i] * ref.eps[k] * u_loc[k * n_occ + j];
      }
      f_loc[i * n_mo + j] = acc;
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    f_loc[(n_occ + a) * n_mo + (n_occ + a)] = ref.eps[n_occ + a];
  }

  std::vector<double> b_loc(naux * n_mo * n_mo, 0.0);
  {
    std::vector<double> tmp(n_mo * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bc = ref.b_can.data() + p * n_mo * n_mo;
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bc, r_mo.data(), tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, r_mo.data(), tmp.data(),
                       b_loc.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
    }
  }

  // 3. Exact canonical DF-MP2 amplitudes T_can and rotated localized seed T0_ij = sum_{kl} U_ki
  // U_lj T_can[k,l].
  std::vector<double> b_can_ov(naux * ov, 0.0), b_loc_ov(naux * ov, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double* bc = ref.b_can.data() + p * n_mo * n_mo;
    const double* bl = b_loc.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        b_can_ov[(p * n_occ + i) * n_vir + a] = bc[i * n_mo + (n_occ + a)];
        b_loc_ov[(p * n_occ + i) * n_vir + a] = bl[i * n_mo + (n_occ + a)];
      }
    }
  }
  std::vector<double> can_ovov(ov * ov, 0.0), loc_ovov(ov * ov, 0.0);
  tensor::cpu_gemm('T', 'N', ov, ov, naux, b_can_ov.data(), b_can_ov.data(), can_ovov.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', ov, ov, naux, b_loc_ov.data(), b_loc_ov.data(), loc_ovov.data(), 1.0,
                   0.0, plan);

  std::vector<double> t_can(oo * vv, 0.0);
  double e_mp2 = 0.0;
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t l = 0; l < n_occ; ++l) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double g_kalb = can_ovov[(k * n_vir + a) * ov + (l * n_vir + b)];
          const double g_kbla = can_ovov[(k * n_vir + b) * ov + (l * n_vir + a)];
          const double denom = ref.eps[k] + ref.eps[l] - ref.eps[n_occ + a] - ref.eps[n_occ + b];
          const double tval = g_kalb / denom;
          t_can[(k * n_occ + l) * vv + a * n_vir + b] = tval;
          e_mp2 += (2.0 * g_kalb - g_kbla) * tval;
        }
      }
    }
  }

  // Rotate T_can -> T0 in localized occupied basis: T0[i, j, ab] = sum_{kl} U[k, i] U[l, j]
  // T_can[k, l, ab].
  std::vector<double> t0_half(oo * vv, 0.0), t0(oo * vv, 0.0);
  tensor::cpu_gemm('T', 'N', n_occ, n_occ * vv, n_occ, u_loc.data(), t_can.data(), t0_half.data(),
                   1.0, 0.0, plan);
  for (std::size_t i = 0; i < n_occ; ++i) {
    tensor::cpu_gemm('T', 'N', n_occ, vv, n_occ, u_loc.data(), t0_half.data() + i * n_occ * vv,
                     t0.data() + i * n_occ * vv, 1.0, 0.0, plan);
  }

  // 4. Build per-pair PNO densities via build-time AOT smooth_pno_pair_density and spectral filters
  // W_ij.
  namespace pno_aot = generativeqc::cc::smooth_pno_aot;
  const std::size_t pno_arena_sz = std::max({
      pno_aot::smooth_pno_pair_density_arena_elements(n_vir),
      pno_aot::smooth_pno_pair_density_vjp_arena_elements(n_vir),
      pno_aot::smooth_pno_weighted_residual_arena_elements(n_vir),
      pno_aot::smooth_pno_weighted_residual_vjp_arena_elements(n_vir),
  });
  std::vector<double> pno_arena(pno_arena_sz, 0.0);

  std::vector<tensor::CpuSymmetricEigenResult> pair_eigs(oo);
  std::vector<std::vector<double>> filters(oo, std::vector<double>(vv, 0.0));
  std::vector<std::vector<double>> filter_eigs(oo, std::vector<double>(n_vir, 1.0));
  std::vector<SmoothPnoPairDiagnostic> pair_diags;

  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      const std::size_t ij = i * n_occ + j;
      const double inv_sym = (i == j) ? 0.5 : 1.0;
      pno_aot::smooth_pno_pair_density_Inputs din{};
      din.inv_sym = &inv_sym;
      din.t = t0.data() + ij * vv;
      const auto dout = pno_aot::run_smooth_pno_pair_density_cpu(
          n_vir, din, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
      total_work += pno_aot::smooth_pno_pair_density_contraction_work(n_vir);

      std::vector<double> d_mat(dout.density, dout.density + vv);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = a + 1; b < n_vir; ++b) {
          const double s = 0.5 * (d_mat[a * n_vir + b] + d_mat[b * n_vir + a]);
          d_mat[a * n_vir + b] = s;
          d_mat[b * n_vir + a] = s;
        }
      }
      pair_eigs[ij] = tensor::cpu_symmetric_eigen(std::move(d_mat), n_vir, plan);

      std::vector<double> w_vals(n_vir, 1.0);
      std::size_t hard_hi = 0, act_lo = 0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double na = pair_eigs[ij].values[a];
        if (na >= n_hi) ++hard_hi;
        if (na > n_lo) ++act_lo;
        if (options.mode == SmoothPnoMode::FullCanonical) {
          w_vals[a] = 1.0;
        } else if (options.mode == SmoothPnoMode::SmoothQuintic) {
          w_vals[a] = quintic_smoothstep(na, n_lo, n_hi);
        } else {
          // HardPnoMp2Recovery and StepWeight both use 1_{n >= n_hi}.
          w_vals[a] = (na >= n_hi) ? 1.0 : 0.0;
        }
      }
      filter_eigs[ij] = w_vals;

      // Assemble W_ij = V diag(w_vals) V^T.
      for (std::size_t k = 0; k < n_vir; ++k) {
        const double wk = w_vals[k];
        if (wk == 0.0) continue;
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double va = pair_eigs[ij].vectors[a * n_vir + k] * wk;
          for (std::size_t b = 0; b < n_vir; ++b) {
            filters[ij][a * n_vir + b] += va * pair_eigs[ij].vectors[b * n_vir + k];
          }
        }
      }
      if (i <= j) {
        pair_diags.push_back(
            SmoothPnoPairDiagnostic{i, j, pair_eigs[ij].values, w_vals, hard_hi, act_lo});
      }
    }
  }

  // Helper to apply one-leg diagonal filter M1_i(x) = W_ii x.
  const bool use_singles_filter =
      options.filter_singles && (options.mode != SmoothPnoMode::FullCanonical);

  // 5. Solve weighted local CCSD amplitude equations F_1 = 0, F_2 = 0 with eigenbasis
  //    preconditioning and Pulay DIIS.
  std::vector<double> t1(ov, 0.0);
  std::vector<double> t2 = t0;
  // In HardPnoMp2Recovery control, project initial t2 into retained PNO subspace (zero outside).
  if (options.mode == SmoothPnoMode::HardPnoMp2Recovery) {
    std::vector<double> tmp(vv, 0.0);
    for (std::size_t ij = 0; ij < oo; ++ij) {
      tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, filters[ij].data(), t2.data() + ij * vv,
                       tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), filters[ij].data(),
                       t2.data() + ij * vv, 1.0, 0.0, plan);
    }
  }

  auto eval_local_corr_energy = [&](const std::vector<double>& a1, const std::vector<double>& a2) {
    double e = 0.0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double tau_ab =
                a2[(i * n_occ + j) * vv + a * n_vir + b] + a1[i * n_vir + a] * a1[j * n_vir + b];
            const double tau_ba =
                a2[(i * n_occ + j) * vv + b * n_vir + a] + a1[i * n_vir + b] * a1[j * n_vir + a];
            e += (2.0 * tau_ab - tau_ba) * loc_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
          }
        }
      }
    }
    return e;
  };

  // Preconditioner in the PNO eigenbasis of pair (i, j):
  //   slope(a, b) = (1 - w_a w_b) * kappa + w_a w_b * (eps_pno_a + eps_pno_b - f_ii - f_jj).
  std::vector<std::vector<double>> pno_vir_diag(oo, std::vector<double>(n_vir, 0.0));
  for (std::size_t ij = 0; ij < oo; ++ij) {
    for (std::size_t p = 0; p < n_vir; ++p) {
      double e_p = 0.0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double v = pair_eigs[ij].vectors[a * n_vir + p];
        e_p += v * v * ref.eps[n_occ + a];
      }
      pno_vir_diag[ij][p] = e_p;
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
          dt1[i * n_vir + a] = -f1[i * n_vir + a] / (ref.eps[n_occ + a] - f_ii);
        }
      } else {
        tensor::cpu_gemv('T', n_vir, n_vir, pair_eigs[ii].vectors.data(), f1.data() + i * n_vir,
                         tmp_v.data(), 1.0, 0.0, plan);
        for (std::size_t p = 0; p < n_vir; ++p) {
          const double w = filter_eigs[ii][p];
          const double gap = std::max(0.05, pno_vir_diag[ii][p] - f_ii);
          const double denom = (1.0 - w) * options.kappa + w * gap;
          tmp_v[p] = -tmp_v[p] / denom;
        }
        tensor::cpu_gemv('N', n_vir, n_vir, pair_eigs[ii].vectors.data(), tmp_v.data(),
                         dt1.data() + i * n_vir, 1.0, 0.0, plan);
      }
    }
    std::vector<double> tmp(vv, 0.0), rot(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double f_ii = f_loc[i * n_mo + i];
      for (std::size_t j = 0; j < n_occ; ++j) {
        const std::size_t ij = i * n_occ + j;
        const double f_jj = f_loc[j * n_mo + j];
        const double* v_mat = pair_eigs[ij].vectors.data();
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, f2.data() + ij * vv, v_mat, tmp.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, v_mat, tmp.data(), rot.data(), 1.0, 0.0,
                         plan);
        for (std::size_t p = 0; p < n_vir; ++p) {
          const double wp = filter_eigs[ij][p];
          for (std::size_t q = 0; q < n_vir; ++q) {
            const double wq = filter_eigs[ij][q];
            const double m = wp * wq;
            const double gap =
                std::max(0.1, pno_vir_diag[ij][p] + pno_vir_diag[ij][q] - f_ii - f_jj);
            const double denom = (1.0 - m) * options.kappa + m * gap;
            rot[p * n_vir + q] = -rot[p * n_vir + q] / denom;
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
  double final_res_norm = 0.0;
  std::size_t ccsd_iters = 0;
  bool converged = false;
  CcsdResidualCache final_cache;

  for (std::size_t iter = 1; iter <= options.ccsd_max_iterations; ++iter) {
    final_cache = eval_t1_dressed_ccsd_residual(n_occ, n_vir, naux, options.ladder_aux_tile, t1, t2,
                                                b_loc, f_loc, plan, total_work);

    // Weighted singles residual F1[i] = kappa * (I - W_ii) t1[i] + W_ii R1[i].
    std::vector<double> f1 = final_cache.r1;
    if (use_singles_filter) {
      std::vector<double> wt(n_vir, 0.0), wr(n_vir, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        const std::size_t ii = i * n_occ + i;
        tensor::cpu_gemv('N', n_vir, n_vir, filters[ii].data(), t1.data() + i * n_vir, wt.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemv('N', n_vir, n_vir, filters[ii].data(), final_cache.r1.data() + i * n_vir,
                         wr.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          f1[i * n_vir + a] = options.kappa * (t1[i * n_vir + a] - wt[a]) + wr[a];
        }
      }
    }

    // Weighted doubles residual F2[i, j] via build-time AOT smooth_pno_weighted_residual!
    std::vector<double> f2(oo * vv, 0.0);
    for (std::size_t ij = 0; ij < oo; ++ij) {
      pno_aot::smooth_pno_weighted_residual_Inputs win{};
      win.filter = filters[ij].data();
      win.kappa = &options.kappa;
      win.r_ccsd = final_cache.r2.data() + ij * vv;
      win.t = t2.data() + ij * vv;
      // In HardPnoMp2Recovery, excluded directions are pinned to 0 (not T0).
      win.t0 = (options.mode == SmoothPnoMode::HardPnoMp2Recovery) ? zero_t0.data()
                                                                   : (t0.data() + ij * vv);
      const auto wout = pno_aot::run_smooth_pno_weighted_residual_cpu(
          n_vir, win, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
      total_work += pno_aot::smooth_pno_weighted_residual_contraction_work(n_vir);
      std::copy_n(wout.residual, vv, f2.data() + ij * vv);
    }

    double res_sq = 0.0;
    for (double v : f1) res_sq += v * v;
    for (double v : f2) res_sq += v * v;
    final_res_norm = std::sqrt(res_sq / static_cast<double>(ov + oo * vv));
    const double cur_e = eval_local_corr_energy(t1, t2);
    const double delta_e = std::isfinite(prev_e) ? std::abs(cur_e - prev_e) : 1.0;
    prev_e = cur_e;
    ccsd_iters = iter;

    if (final_res_norm < options.ccsd_amplitude_tolerance &&
        delta_e < options.ccsd_energy_tolerance) {
      converged = true;
      break;
    }

    std::vector<double> dt1, dt2;
    precondition_step(f1, f2, dt1, dt2);
    for (std::size_t k = 0; k < ov; ++k) t1[k] += dt1[k];
    for (std::size_t k = 0; k < oo * vv; ++k) t2[k] += dt2[k];

    // Enforce exact pair symmetry t2[j, i, b, a] = t2[i, j, a, b].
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
    throw std::runtime_error("Smooth PNO DF-CCSD failed to converge within ccsd_max_iterations");
  }

  // Final energy assembly:
  //   SmoothQuintic / StepWeight / FullCanonical: E_corr = E_MP2 + (E_c(T1, T2) - E_c(0, T0))
  //   HardPnoMp2Recovery: E_corr = E_MP2 + (E_c(T1, T2_proj) - E_c(0, P T0 P))
  double e_t0_baseline = e_mp2;
  if (options.mode == SmoothPnoMode::HardPnoMp2Recovery) {
    std::vector<double> t0_proj(oo * vv, 0.0), tmp(vv, 0.0);
    for (std::size_t ij = 0; ij < oo; ++ij) {
      tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, filters[ij].data(), t0.data() + ij * vv,
                       tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), filters[ij].data(),
                       t0_proj.data() + ij * vv, 1.0, 0.0, plan);
    }
    std::vector<double> z1(ov, 0.0);
    e_t0_baseline = eval_local_corr_energy(z1, t0_proj);
  }
  const double e_cc_loc = eval_local_corr_energy(t1, t2);
  const double delta_cc = e_cc_loc - e_t0_baseline;
  const double e_corr = e_mp2 + delta_cc;

  SmoothPnoCcsdResult res;
  res.hf_energy = ref.total_energy;
  res.mp2_corr_energy = e_mp2;
  res.local_cc_increment_energy = delta_cc;
  res.corr_energy = e_corr;
  res.total_energy = ref.total_energy + e_corr;
  res.n_occ = n_occ;
  res.n_vir = n_vir;
  res.n_aux = naux;
  res.scf_iterations = ref.iterations;
  res.localization_sweeps = pm.sweeps;
  res.localization_objective = pm.objective;
  res.localization_gradient = pm.gradient_max;
  res.ccsd_iterations = ccsd_iters;
  res.ccsd_residual_norm = final_res_norm;
  res.resolved_n_lo = n_lo;
  res.resolved_n_hi = n_hi;
  res.localization_rotation = u_loc;
  res.pair_diagnostics = std::move(pair_diags);

  if (!options.compute_forces) {
    res.contraction_work = total_work;
    return res;
  }

  // ============================================================================================
  // 6. FULL RELAXED ANALYTIC NUCLEAR FORCES:
  //    Weighted Lambda Solver -> Filter Fréchet VJP -> Pair Density VJP -> Localized MP2 VJP
  //    -> Pipek-Mezey CPL -> Whitened DF Daleckii-Krein -> Canonical RHF CPHF Z-Vector!
  // ============================================================================================

  // 6a. Direct energy derivatives dE_c(T1, T2)/dT1 and dE_c(T1, T2)/dT2.
  std::vector<double> de_dt1(ov, 0.0), de_dt2(oo * vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double g_iajb = loc_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
          const double g_ibja = loc_ovov[(i * n_vir + b) * ov + (j * n_vir + a)];
          const double l_g = 2.0 * g_iajb - g_ibja;
          de_dt2[(i * n_occ + j) * vv + a * n_vir + b] = l_g;
          de_dt1[i * n_vir + a] += 2.0 * l_g * t1[j * n_vir + b];
        }
      }
    }
  }

  // 6b. Solve linear weighted Lambda adjoint system:
  //       (dF/dT)^T Lambda = -dE_c/dT
  //     via right-preconditioned GMRES using the PNO-eigenbasis preconditioner and exact
  //     unpreconditioned residual verification.
  // Closed-shell pair symmetry projector S[i,j,a,b] = 0.5 * (X[i,j,a,b] + X[j,i,b,a]).
  // Because T2(R) is pair-symmetric at every geometry, only the symmetric projection of
  // dL/dT2 couples to dT2/dR; keeping Lambda_2 and its Jacobian-transpose action in this
  // invariant subspace restores the exact diagonal (eps_a + eps_b - eps_i - eps_j) spectrum
  // for preconditioned GMRES and guarantees the exact oo_tri pair-symmetric ladder VJP.
  auto symmetrize_pair = [&](std::vector<double>& v) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = i; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
            const std::size_t jiba = (j * n_occ + i) * vv + b * n_vir + a;
            const double s = 0.5 * (v[ijab] + v[jiba]);
            v[ijab] = s;
            v[jiba] = s;
          }
        }
      }
    }
  };

  const std::size_t amp_dim = ov + oo * vv;
  symmetrize_pair(de_dt2);
  std::vector<double> rhs_lam(amp_dim, 0.0);
  for (std::size_t k = 0; k < ov; ++k) rhs_lam[k] = -de_dt1[k];
  for (std::size_t k = 0; k < oo * vv; ++k) rhs_lam[ov + k] = -de_dt2[k];

  std::vector<double> lam1(ov, 0.0), lam2(oo * vv, 0.0);
  precondition_step(de_dt1, de_dt2, lam1, lam2);
  symmetrize_pair(lam2);
  std::vector<double> lam_guess(amp_dim, 0.0);
  std::copy(lam1.begin(), lam1.end(), lam_guess.begin());
  std::copy(lam2.begin(), lam2.end(), lam_guess.begin() + static_cast<std::ptrdiff_t>(ov));

  auto apply_lambda_jac_t = [&](std::span<const double> x, std::span<double> y) {
    std::vector<double> x1(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(ov));
    std::vector<double> x2(x.begin() + static_cast<std::ptrdiff_t>(ov), x.end());
    symmetrize_pair(x2);
    std::vector<double> bar_r1_ccsd = x1;
    std::vector<double> bar_t1_direct(ov, 0.0);
    if (use_singles_filter) {
      std::vector<double> w_lam(n_vir, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i) {
        const std::size_t ii = i * n_occ + i;
        tensor::cpu_gemv('N', n_vir, n_vir, filters[ii].data(), x1.data() + i * n_vir, w_lam.data(),
                         1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          bar_r1_ccsd[i * n_vir + a] = w_lam[a];
          bar_t1_direct[i * n_vir + a] = options.kappa * (x1[i * n_vir + a] - w_lam[a]);
        }
      }
    }
    std::vector<double> bar_r2_ccsd(oo * vv, 0.0);
    std::vector<double> bar_t2_direct(oo * vv, 0.0);
    for (std::size_t ij = 0; ij < oo; ++ij) {
      pno_aot::smooth_pno_weighted_residual_vjp_Inputs vin{};
      vin.bar_residual = x2.data() + ij * vv;
      vin.filter = filters[ij].data();
      vin.kappa = &options.kappa;
      vin.r_ccsd = final_cache.r2.data() + ij * vv;
      vin.t = t2.data() + ij * vv;
      vin.t0 = t0.data() + ij * vv;
      const auto vout = pno_aot::run_smooth_pno_weighted_residual_vjp_cpu(
          n_vir, vin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
      total_work += pno_aot::smooth_pno_weighted_residual_vjp_contraction_work(n_vir);
      std::copy_n(vout.bar_r_ccsd, vv, bar_r2_ccsd.data() + ij * vv);
      std::copy_n(vout.bar_t, vv, bar_t2_direct.data() + ij * vv);
    }
    const auto rvjp = vjp_t1_dressed_ccsd_residual(n_occ, n_vir, naux, options.ladder_aux_tile, t2,
                                                   b_loc, final_cache, bar_r1_ccsd, bar_r2_ccsd,
                                                   false, plan, total_work);
    std::vector<double> y2(oo * vv, 0.0);
    for (std::size_t k = 0; k < ov; ++k) y[k] = bar_t1_direct[k] + rvjp.bar_t1[k];
    for (std::size_t k = 0; k < oo * vv; ++k) y2[k] = bar_t2_direct[k] + rvjp.bar_t2[k];
    symmetrize_pair(y2);
    std::copy_n(y2.data(), oo * vv, y.data() + ov);
  };

  auto apply_lambda_precond = [&](std::span<const double> x, std::span<double> y) {
    std::vector<double> x1(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(ov));
    std::vector<double> x2(x.begin() + static_cast<std::ptrdiff_t>(ov), x.end());
    std::vector<double> p1, p2;
    precondition_step(x1, x2, p1, p2);
    symmetrize_pair(p2);
    // precondition_step computes -M^{-1} x; negate to apply +M^{-1} x.
    for (std::size_t k = 0; k < ov; ++k) y[k] = -p1[k];
    for (std::size_t k = 0; k < oo * vv; ++k) y[ov + k] = -p2[k];
  };

  const response::LinearResponseProblem lambda_problem(amp_dim, apply_lambda_jac_t);
  response::GmresOptions gmres_opts{};
  const double rms_to_l2 = std::sqrt(static_cast<double>(amp_dim));
  gmres_opts.absolute_tolerance = 0.5 * options.lambda_tolerance * rms_to_l2;
  gmres_opts.relative_tolerance = 1.0e-13;
  gmres_opts.restart = std::min<std::size_t>(std::max<std::size_t>(amp_dim, 1), 24);
  gmres_opts.max_iterations = std::max<std::size_t>(options.lambda_max_iterations, 64);
  gmres_opts.true_residual_every = gmres_opts.restart;
  gmres_opts.max_workspace_bytes =
      std::max<std::size_t>(64ULL << 20, (gmres_opts.restart + 10) * amp_dim * sizeof(double) * 4);
  const auto lambda_plan = response::prepare_response(lambda_problem, gmres_opts);
  const auto lambda_res = response::solve_response(lambda_plan, lambda_problem, rhs_lam, lam_guess,
                                                   {}, apply_lambda_precond);
  const double lam_res_norm = lambda_res.residual_norm / rms_to_l2;
  if (!(lambda_res.converged() || lambda_res.status == response::GmresStatus::zero_rhs) ||
      !std::isfinite(lam_res_norm) || lam_res_norm >= options.lambda_tolerance) {
    throw std::runtime_error(
        std::string("Smooth PNO DF-CCSD Lambda solver failed to converge: status=") +
        response::gmres_status_name(lambda_res.status) +
        " rms_res=" + std::to_string(lam_res_norm));
  }
  std::copy_n(lambda_res.solution.data(), ov, lam1.data());
  std::copy_n(lambda_res.solution.data() + ov, oo * vv, lam2.data());
  res.lambda_iterations = lambda_res.iterations;
  res.lambda_residual_norm = lam_res_norm;

  // 6c. Final parameter pullback at converged (Lambda_1, Lambda_2):
  //     -> bar_r_ccsd, bar_filter, bar_t0.
  std::vector<double> bar_r1_ccsd = lam1;
  std::vector<std::vector<double>> bar_filters(oo, std::vector<double>(vv, 0.0));
  if (use_singles_filter) {
    std::vector<double> w_lam(n_vir, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      const std::size_t ii = i * n_occ + i;
      tensor::cpu_gemv('N', n_vir, n_vir, filters[ii].data(), lam1.data() + i * n_vir, w_lam.data(),
                       1.0, 0.0, plan);
      for (std::size_t a = 0; a < n_vir; ++a) {
        bar_r1_ccsd[i * n_vir + a] = w_lam[a];
        for (std::size_t b = 0; b < n_vir; ++b) {
          // F1[i, a] = kappa * t1[i, a] + sum_b W_ii[a, b] * (R1[i, b] - kappa * t1[i, b])
          bar_filters[ii][a * n_vir + b] +=
              lam1[i * n_vir + a] *
              (final_cache.r1[i * n_vir + b] - options.kappa * t1[i * n_vir + b]);
        }
      }
    }
  }

  std::vector<double> bar_r2_ccsd(oo * vv, 0.0);
  std::vector<double> bar_t0(oo * vv, 0.0);
  for (std::size_t ij = 0; ij < oo; ++ij) {
    pno_aot::smooth_pno_weighted_residual_vjp_Inputs vin{};
    vin.bar_residual = lam2.data() + ij * vv;
    vin.filter = filters[ij].data();
    vin.kappa = &options.kappa;
    vin.r_ccsd = final_cache.r2.data() + ij * vv;
    vin.t = t2.data() + ij * vv;
    vin.t0 = t0.data() + ij * vv;
    const auto vout = pno_aot::run_smooth_pno_weighted_residual_vjp_cpu(
        n_vir, vin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
    total_work += pno_aot::smooth_pno_weighted_residual_vjp_contraction_work(n_vir);
    std::copy_n(vout.bar_r_ccsd, vv, bar_r2_ccsd.data() + ij * vv);
    std::copy_n(vout.bar_t0, vv, bar_t0.data() + ij * vv);
    for (std::size_t ab = 0; ab < vv; ++ab) {
      bar_filters[ij][ab] += vout.bar_filter[ab];
    }
  }

  // 6d. Pull back bar_filters -> Fréchet derivative bar_D -> AOT pair_density_vjp -> bar_t0!
  if (options.mode == SmoothPnoMode::SmoothQuintic && !options.omit_filter_response_for_test) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const std::size_t ij = i * n_occ + j;
        const auto bar_d =
            frechet_filter_vjp(pair_eigs[ij], bar_filters[ij], n_vir, n_lo, n_hi, plan);
        const double inv_sym = (i == j) ? 0.5 : 1.0;
        pno_aot::smooth_pno_pair_density_vjp_Inputs pvin{};
        pvin.bar_density = bar_d.data();
        pvin.inv_sym = &inv_sym;
        pvin.t = t0.data() + ij * vv;
        const auto pvout = pno_aot::run_smooth_pno_pair_density_vjp_cpu(
            n_vir, pvin, pno_arena.data(), pno_arena.size(), &dispatch_smooth_gemm);
        total_work += pno_aot::smooth_pno_pair_density_vjp_contraction_work(n_vir);
        for (std::size_t ab = 0; ab < vv; ++ab) {
          bar_t0[ij * vv + ab] += pvout.bar_t[ab];
        }
      }
    }
  }

  // 6e. Pull back CCSD residual + direct E_c(T1, T2) into bar_b_loc and bar_f_loc!
  const auto full_vjp =
      vjp_t1_dressed_ccsd_residual(n_occ, n_vir, naux, options.ladder_aux_tile, t2, b_loc,
                                   final_cache, bar_r1_ccsd, bar_r2_ccsd, true, plan, total_work);
  std::vector<double> bar_b_loc = full_vjp.bar_b_loc;
  std::vector<double> bar_f_loc = full_vjp.bar_f_loc;

  // Add direct dE_c(T1, T2) / d(loc_ovov) -> bar_b_loc_ov -> bar_b_loc.
  {
    std::vector<double> bar_loc_ovov(ov * ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double tau_ab =
                t2[(i * n_occ + j) * vv + a * n_vir + b] + t1[i * n_vir + a] * t1[j * n_vir + b];
            const double tau_ba =
                t2[(i * n_occ + j) * vv + b * n_vir + a] + t1[i * n_vir + b] * t1[j * n_vir + a];
            bar_loc_ovov[(i * n_vir + a) * ov + (j * n_vir + b)] += 2.0 * tau_ab - tau_ba;
          }
        }
      }
    }
    std::vector<double> bar_sym(ov * ov, 0.0);
    for (std::size_t p = 0; p < ov; ++p) {
      for (std::size_t q = 0; q < ov; ++q) {
        bar_sym[p * ov + q] = bar_loc_ovov[p * ov + q] + bar_loc_ovov[q * ov + p];
      }
    }
    std::vector<double> bar_bov(naux * ov, 0.0);
    tensor::cpu_gemm('N', 'N', naux, ov, ov, b_loc_ov.data(), bar_sym.data(), bar_bov.data(), 1.0,
                     0.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      double* bbl = bar_b_loc.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double v = bar_bov[(p * n_occ + i) * n_vir + a];
          // b_loc[P, i, n_occ+a] was read (symmetric in p, q, so put in upper slot; symmetrized
          // below).
          bbl[i * n_mo + (n_occ + a)] += v;
        }
      }
    }
  }

  // 6f. Rotate bar_b_loc, bar_f_loc, and bar_t0 back to canonical (bar_b_can, bar_eps, bar_u)!
  std::vector<double> bar_b_can(naux * n_mo * n_mo, 0.0);
  std::vector<double> bar_eps(n_mo, 0.0);
  std::vector<double> bar_u(oo, 0.0);

  // Pull back b_loc[P] = R_mo^T b_can[P] R_mo.
  {
    std::vector<double> bar_rmo(n_mo * n_mo, 0.0), tmp(n_mo * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bc = ref.b_can.data() + p * n_mo * n_mo;
      const double* bbl = bar_b_loc.data() + p * n_mo * n_mo;
      // Symmetrize bbl+bbl^T for R_mo derivative since b_can[P] is symmetric.
      std::vector<double> bbl_s(n_mo * n_mo, 0.0);
      for (std::size_t r = 0; r < n_mo; ++r) {
        for (std::size_t s = 0; s < n_mo; ++s) {
          bbl_s[r * n_mo + s] = bbl[r * n_mo + s] + bbl[s * n_mo + r];
        }
      }
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bc, r_mo.data(), tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp.data(), bbl_s.data(), bar_rmo.data(), 1.0,
                       1.0, plan);
      // bar_b_can[P] = R_mo * bbl * R_mo^T.
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, r_mo.data(), bbl, tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp.data(), r_mo.data(),
                       bar_b_can.data() + p * n_mo * n_mo, 1.0, 1.0, plan);
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        bar_u[i * n_occ + j] += bar_rmo[i * n_mo + j];
      }
    }
  }

  // Pull back f_loc: f_loc[oo] = U^T diag(eps_o) U, f_loc[vv] = diag(eps_v).
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double bf = bar_f_loc[i * n_mo + j];
        bar_eps[k] += u_loc[k * n_occ + i] * bf * u_loc[k * n_occ + j];
        bar_u[k * n_occ + i] += ref.eps[k] * u_loc[k * n_occ + j] * (bf + bar_f_loc[j * n_mo + i]);
      }
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    bar_eps[n_occ + a] += bar_f_loc[(n_occ + a) * n_mo + (n_occ + a)];
  }

  // Pull back bar_t0 through T0[i, j, ab] = sum_{kl} U[k, i] U[l, j] T_can[k, l, ab].
  //   bar_t0_half[k, j, ab] = sum_i U[k, i] bar_t0[i, j, ab]
  //   bar_t_can[k, l, ab]   = sum_j U[l, j] bar_t0_half[k, j, ab]
  //   bar_u[k, i] += sum_{j, ab} bar_t0[i, j, ab] * (sum_l U[l, j] T_can[k, l, ab])
  //   bar_u[l, j] += sum_{i, ab} bar_t0[i, j, ab] * t0_half[i, l, ab]
  {
    // Compute t_can_r[k, j, ab] = sum_l T_can[k, l, ab] * U[l, j]
    std::vector<double> t_can_r(oo * vv, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      tensor::cpu_gemm('T', 'N', n_occ, vv, n_occ, u_loc.data(), t_can.data() + k * n_occ * vv,
                       t_can_r.data() + k * n_occ * vv, 1.0, 0.0, plan);
    }
    // bar_u[k, i] += sum_{j, ab} t_can_r[k, j, ab] * bar_t0[i, j, ab]
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_occ * vv, t_can_r.data(), bar_t0.data(),
                     bar_u.data(), 1.0, 1.0, plan);
    // bar_u[l, j] += sum_{i, ab} t0_half[i, l, ab] * bar_t0[i, j, ab]
    for (std::size_t i = 0; i < n_occ; ++i) {
      tensor::cpu_gemm('N', 'T', n_occ, n_occ, vv, t0_half.data() + i * n_occ * vv,
                       bar_t0.data() + i * n_occ * vv, bar_u.data(), 1.0, 1.0, plan);
    }

    // bar_t_can[k, l, ab] = sum_{i, j} U[k, i] U[l, j] bar_t0[i, j, ab]
    std::vector<double> bar_t0_h(oo * vv, 0.0), bar_t_can(oo * vv, 0.0);
    tensor::cpu_gemm('N', 'N', n_occ, n_occ * vv, n_occ, u_loc.data(), bar_t0.data(),
                     bar_t0_h.data(), 1.0, 0.0, plan);
    for (std::size_t k = 0; k < n_occ; ++k) {
      tensor::cpu_gemm('N', 'N', n_occ, vv, n_occ, u_loc.data(), bar_t0_h.data() + k * n_occ * vv,
                       bar_t_can.data() + k * n_occ * vv, 1.0, 0.0, plan);
    }

    // Pull back bar_t_can through T_can[k, l, a, b] = can_ovov[ka, lb] / (eps_k + eps_l - eps_a -
    // eps_b).
    std::vector<double> bar_can_ovov(ov * ov, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double bt = bar_t_can[(k * n_occ + l) * vv + a * n_vir + b];
            const double denom = ref.eps[k] + ref.eps[l] - ref.eps[n_occ + a] - ref.eps[n_occ + b];
            const double inv_d = 1.0 / denom;
            bar_can_ovov[(k * n_vir + a) * ov + (l * n_vir + b)] += bt * inv_d;
            const double bar_den = -bt * t_can[(k * n_occ + l) * vv + a * n_vir + b] * inv_d;
            bar_eps[k] += bar_den;
            bar_eps[l] += bar_den;
            bar_eps[n_occ + a] -= bar_den;
            bar_eps[n_occ + b] -= bar_den;
          }
        }
      }
    }
    std::vector<double> bar_cov_s(ov * ov, 0.0);
    for (std::size_t p = 0; p < ov; ++p) {
      for (std::size_t q = 0; q < ov; ++q) {
        bar_cov_s[p * ov + q] = bar_can_ovov[p * ov + q] + bar_can_ovov[q * ov + p];
      }
    }
    std::vector<double> bar_bcov(naux * ov, 0.0);
    tensor::cpu_gemm('N', 'N', naux, ov, ov, b_can_ov.data(), bar_cov_s.data(), bar_bcov.data(),
                     1.0, 0.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      double* bbc = bar_b_can.data() + p * n_mo * n_mo;
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          bbc[k * n_mo + (n_occ + a)] += bar_bcov[(p * n_occ + k) * n_vir + a];
        }
      }
    }
  }

  // 6g. Pull back bar_u through exact Pipek-Mezey CPL into bar_c_obs and bar_s_ao!
  const std::size_t ncoord = obs_system.atoms.size() * 3;
  std::vector<double> bar_c_obs(nbf * n_mo, 0.0);
  std::vector<double> bar_s_ao(nbf * nbf, 0.0);
  if (do_localize) {
    res.cpl_residual_norm =
        pullback_cpl_pipek_mezey(pm, ref.one_e.overlap, bar_u, plan, bar_c_obs, n_mo, bar_s_ao);
  }

  // 6h-6i. Pull back canonical DF/MO/AO adjoints through Daleckii-Krein and RHF CPHF Z-vector!
  const std::vector<double> grad_corr = assemble_rhf_cphf_and_df_gradient(
      ref, bar_b_can, std::move(bar_c_obs), bar_eps, std::move(bar_s_ao), {}, {}, plan);

  res.hf_forces = compute_df_rhf_forces(ref, plan);
  res.corr_forces.assign(ncoord, 0.0);
  res.total_forces.assign(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    res.corr_forces[coord] = -grad_corr[coord];
    res.total_forces[coord] = res.hf_forces[coord] + res.corr_forces[coord];
  }
  res.contraction_work = total_work;
  return res;
}

}  // namespace generativeqc::local_cc
