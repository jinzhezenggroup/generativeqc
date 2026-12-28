#include "posthf/f12_molecular.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "f12/generated_f12_cabs_singles_cpu.hpp"
#include "f12/generated_f12_coulomb_fit_cpu.hpp"
#include "f12/generated_f12_mp2_molecular_pair_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_runtime.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "posthf/smooth_dlpno_local_f12_cuda_ops.hpp"
#endif
#include "tensor/cpu_gemm_compensated.hpp"

namespace generativeqc::f12 {
namespace {

struct CompensatedDouble {
  double hi{0.0};
  double lo{0.0};
};

inline void dd_add(CompensatedDouble& acc, double b) noexcept {
  const double s = acc.hi + b;
  const double v = s - acc.hi;
  const double e = (acc.hi - (s - v)) + (b - v);
  const double t = acc.lo + e;
  const double hi = s + t;
  acc.lo = (s - hi) + t;
  acc.hi = hi;
}

inline void dd_fma(CompensatedDouble& acc, double a, double b) noexcept {
  const double p = a * b;
  const double err = std::fma(a, b, -p);
  dd_add(acc, p);
  dd_add(acc, err);
}

tensor::CpuSymmetricEigenResult symmetric_eigen_precise(std::vector<double> matrix, std::size_t n,
                                                        const tensor::CpuLinalgPlan& plan) {
  if (tensor::resolve_cpu_linalg_provider(plan, true) == tensor::CpuLinalgProvider::scalar) {
    double scale = 0.0;
    (void)core::finite_max_abs(matrix, scale);
    if (scale > 0.0 && std::isfinite(scale)) {
      tensor::CpuLinalgPlan scalar_plan = plan;
      scalar_plan.provider = tensor::CpuLinalgProvider::scalar;
      const double cap = std::max(4.0 * std::numeric_limits<double>::epsilon() * scale, 1.0e-300);
      return tensor::cpu_symmetric_eigen(std::move(matrix), n, scalar_plan, cap);
    }
  }
  return tensor::cpu_symmetric_eigen(std::move(matrix), n, plan);
}

thread_local const tensor::CpuLinalgPlan* g_mol_linalg_plan = nullptr;
thread_local bool g_mol_use_compensated_gemm = false;

class ScopedMolLinalgPlan {
 public:
  explicit ScopedMolLinalgPlan(const tensor::CpuLinalgPlan& plan,
                               bool use_compensated_gemm = false) noexcept
      : previous_(g_mol_linalg_plan), previous_compensated_(g_mol_use_compensated_gemm) {
    g_mol_linalg_plan = &plan;
    g_mol_use_compensated_gemm = use_compensated_gemm;
  }
  ~ScopedMolLinalgPlan() noexcept {
    g_mol_linalg_plan = previous_;
    g_mol_use_compensated_gemm = previous_compensated_;
  }
  ScopedMolLinalgPlan(const ScopedMolLinalgPlan&) = delete;
  ScopedMolLinalgPlan& operator=(const ScopedMolLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
  bool previous_compensated_;
};

// Under ill-conditioned inverse-Cholesky RI metrics (cond(J) ~ 1e10), fitted Coulomb
// amplitudes reach O(1e4..1e5) and robust DF F12 pair contractions cancel O(1e8..1e10)
// down to O(1). Portable double-double accumulation avoids O(1e-10 Ha) uncompensated
// scalar-GEMM rounding noise without affecting normal well-conditioned metrics.
void dispatch_mol_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                       double alpha, const double* a, std::size_t lda, const double* b,
                       std::size_t ldb, double beta, double* c, std::size_t ldc) {
  if (g_mol_use_compensated_gemm) {
    tensor::cpu_gemm_compensated(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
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
        (b.atoms[i].ecp_core != 0 && a.atoms[i].ecp_core != b.atoms[i].ecp_core)) {
      throw std::invalid_argument(std::string(label) + " atomic species mismatch");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (std::abs(a.atoms[i].position[axis] - b.atoms[i].position[axis]) > 1e-12) {
        throw std::invalid_argument(std::string(label) + " geometry mismatch");
      }
    }
  }
}

// Factor an F12 Coulomb metric (#3529): in the full-rank RI regime (threshold <= 1e-10),
// use the shared RI whitener with inverse-Cholesky retry (cutoff = 1e-12, residual <= 2e-7)
// and fail-closed rank-deficiency rejection; when a caller explicitly requests spectral
// truncation (> 1e-10), preserve truncated symmetric J^{-1/2}.
integrals::DensityFittingMetricFactor factor_f12_coulomb_metric(const std::vector<double>& metric,
                                                                std::size_t naux,
                                                                double metric_relative_threshold,
                                                                bool retain_eigenpairs,
                                                                const tensor::CpuLinalgPlan& plan) {
  if (metric_relative_threshold <= 1.0e-10) {
    return integrals::factor_density_fitting_metric_ri_whitener(
        metric, naux, metric_relative_threshold, /*retry_relative_threshold=*/1.0e-12,
        /*residual_tolerance=*/2.0e-7, retain_eigenpairs, plan);
  }
  return integrals::factor_density_fitting_metric(metric, naux, metric_relative_threshold);
}

// Apply J^{-1} = W^T W (or truncated J^+ = W^T W) in factored form `out = W^T (W rhs)`
// so ill-conditioned RI metrics (cond(J) ~ 1e10..4e10) never square cond(W) into J^{-1}.
// Processes wide column panels in bounded blocks (<= 4 MiB scratch) so large RI panels
// never allocate an O(naux * n_occ * n_ri) whitened temporary.
void apply_coulomb_metric_inverse(const integrals::DensityFittingMetricFactor& factor,
                                  const double* rhs, std::size_t cols, double* out, double alpha,
                                  double beta, const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = factor.dimension;
  if (cols == 0 || naux == 0) return;
  // When the metric required inverse-Cholesky whitening (cond(J) ~ 1e10), W = L^{-1}
  // has entries of order 1e5 and W^T (W * rhs) suffers ~10 digits of cancellation in
  // plain FP64 BLAS. Accumulate both triangular products in double-double precision.
  if (factor.used_inverse_cholesky) {
    const double* w = factor.inverse_square_root.data();
    constexpr std::size_t kScratchBytes = 4ULL * 1024ULL * 1024ULL;
    const std::size_t max_block_cols =
        std::max<std::size_t>(1, kScratchBytes / (naux * sizeof(CompensatedDouble)));
    std::vector<CompensatedDouble> whitened_blk(naux * std::min(cols, max_block_cols));
    for (std::size_t c0 = 0; c0 < cols; c0 += max_block_cols) {
      const std::size_t blk = std::min(max_block_cols, cols - c0);
      for (std::size_t p = 0; p < naux; ++p) {
        const double* wp = w + p * naux;
        CompensatedDouble* w_row = whitened_blk.data() + p * blk;
        for (std::size_t j = 0; j < blk; ++j) {
          CompensatedDouble acc{};
          const std::size_t c = c0 + j;
          for (std::size_t q = 0; q <= p; ++q) {
            if (wp[q] != 0.0) dd_fma(acc, wp[q], rhs[q * cols + c]);
          }
          w_row[j] = acc;
        }
      }
      for (std::size_t q = 0; q < naux; ++q) {
        double* out_row = out + q * cols + c0;
        for (std::size_t j = 0; j < blk; ++j) {
          CompensatedDouble acc{};
          for (std::size_t p = q; p < naux; ++p) {
            const double wpq = w[p * naux + q];
            if (wpq != 0.0) {
              const auto& wv = whitened_blk[p * blk + j];
              dd_fma(acc, wpq, wv.hi);
              if (wv.lo != 0.0) dd_fma(acc, wpq, wv.lo);
            }
          }
          const double val = alpha * (acc.hi + acc.lo);
          out_row[j] = (beta == 0.0) ? val : (beta * out_row[j] + val);
        }
      }
    }
    return;
  }
  if (cols == 1) {
    std::vector<double> whitened(naux, 0.0);
    tensor::cpu_gemv('N', naux, naux, factor.inverse_square_root.data(), rhs, whitened.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemv('T', naux, naux, factor.inverse_square_root.data(), whitened.data(), out,
                     alpha, beta, plan);
    return;
  }
  constexpr std::size_t kScratchBytes = 4ULL * 1024ULL * 1024ULL;
  const std::size_t max_block_cols =
      std::max<std::size_t>(1, kScratchBytes / (naux * sizeof(double)));
  if (cols <= max_block_cols) {
    std::vector<double> whitened(naux * cols, 0.0);
    tensor::cpu_gemm('N', 'N', naux, cols, naux, factor.inverse_square_root.data(), rhs,
                     whitened.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', naux, cols, naux, factor.inverse_square_root.data(), whitened.data(),
                     out, alpha, beta, plan);
    return;
  }
  std::vector<double> rhs_blk(naux * max_block_cols, 0.0);
  std::vector<double> whitened_blk(naux * max_block_cols, 0.0);
  std::vector<double> out_blk(naux * max_block_cols, 0.0);
  for (std::size_t c0 = 0; c0 < cols; c0 += max_block_cols) {
    const std::size_t blk = std::min(max_block_cols, cols - c0);
    for (std::size_t a = 0; a < naux; ++a) {
      std::copy_n(rhs + a * cols + c0, blk, rhs_blk.data() + a * blk);
    }
    tensor::cpu_gemm('N', 'N', naux, blk, naux, factor.inverse_square_root.data(), rhs_blk.data(),
                     whitened_blk.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', naux, blk, naux, factor.inverse_square_root.data(),
                     whitened_blk.data(), out_blk.data(), 1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      double* dst = out + a * cols + c0;
      const double* src = out_blk.data() + a * blk;
      if (beta == 0.0) {
        for (std::size_t j = 0; j < blk; ++j) dst[j] = alpha * src[j];
      } else {
        for (std::size_t j = 0; j < blk; ++j) dst[j] = beta * dst[j] + alpha * src[j];
      }
    }
  }
}

std::vector<double> coulomb_metric_inverse_pullback(
    const std::vector<double>& metric, const integrals::DensityFittingMetricFactor& factor,
    const std::vector<double>& bar_j_inv, double metric_relative_threshold,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = factor.dimension;
  if (factor.effective_rank == naux && factor.response_valid) {
    return integrals::density_fitting_full_rank_inverse_response(factor, bar_j_inv, plan);
  }
  std::vector<double> j_inv(naux * naux, 0.0);
  tensor::cpu_gemm('T', 'N', naux, naux, naux, factor.inverse_square_root.data(),
                   factor.inverse_square_root.data(), j_inv.data(), 1.0, 0.0, plan);
  return integrals::density_fitting_metric_response(metric, j_inv, bar_j_inv, naux,
                                                    metric_relative_threshold,
                                                    tensor::SymmetricMatrixFunction::pseudoinverse);
}

std::vector<double> coulomb_metric_whitener_pullback(
    const std::vector<double>& metric, const integrals::DensityFittingMetricFactor& factor,
    const std::vector<double>& bar_w, double metric_relative_threshold,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = factor.dimension;
  if (factor.effective_rank == naux && factor.response_valid &&
      (factor.used_inverse_cholesky || !factor.eigenvalues.empty())) {
    return integrals::density_fitting_ri_whitener_response(factor, bar_w, plan);
  }
  return integrals::density_fitting_metric_response(metric, factor.inverse_square_root, bar_w, naux,
                                                    metric_relative_threshold,
                                                    tensor::SymmetricMatrixFunction::inverse_sqrt);
}

// Factored inverse-Cholesky whitener pullback directly from M = bar_B * B^T (where B = W * raw),
// keeping M O(1) before applying W^T K W and avoiding both cond(W) amplification of bar_W * W^T
// and O(cond(J)) cancellation from forming (W^T bar_B) * (W^T B)^T.
std::vector<double> coulomb_metric_cholesky_gram_pullback(
    const integrals::DensityFittingMetricFactor& factor, const std::vector<double>& m_mat,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = factor.dimension;
  std::vector<double> k_mat(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    k_mat[i * n + i] = -0.5 * m_mat[i * n + i];
    for (std::size_t j = 0; j < i; ++j) {
      const double v = -0.5 * m_mat[i * n + j];
      k_mat[i * n + j] = v;
      k_mat[j * n + i] = v;
    }
  }
  std::vector<double> tmp(n * n, 0.0);
  std::vector<double> bar_j(n * n, 0.0);
  tensor::cpu_gemm('T', 'N', n, n, n, factor.inverse_square_root.data(), k_mat.data(), tmp.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), factor.inverse_square_root.data(), bar_j.data(),
                   1.0, 0.0, plan);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const double s = std::midpoint(bar_j[i * n + j], bar_j[j * n + i]);
      bar_j[i * n + j] = s;
      bar_j[j * n + i] = s;
    }
  }
  return bar_j;
}

struct DfRhfResult {
  double total_energy{0.0};
  std::size_t n_occ{0};
  std::size_t n_mo{0};
  std::size_t nbf{0};
  std::size_t naux{0};
  std::size_t iterations{0};
  std::size_t stability_restarts{0};
  double metric_relative_threshold{1.0e-10};
  double homo_energy{0.0};
  double lumo_energy{0.0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::optional<scf::UhfStabilityResult> external_stability;
  std::vector<double> mo_coefficients;  // [n_obs, n_mo], row-major
  std::vector<double> orbital_energies;
  std::vector<double> b_mo;  // [naux, n_mo, n_mo] whitened JK DF tensor in OBS MO basis
  integrals::IntegralData one_e;
  integrals::DensityFittingIntegralData df;
  integrals::DensityFittingMetricFactor metric_factor;
};

DfRhfResult run_closed_shell_df_rhf(const core::System& obs_system,
                                    const core::System& df_aux_system, bool include_derivatives,
                                    const MolecularDfMp2F12Options& options) {
  if (obs_system.multiplicity != 1) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                              "DF-MP2-F12 currently requires closed-shell multiplicity=1");
  }
  // Delegate closed-shell DF-RHF SCF (plus optional cross-basis density warm-start,
  // internal RHF->RHF stability verification with damped-DIIS downhill restarts, and
  // read-only RHF->UHF external stability diagnostic) to the single native stability solver.
  scf::DfRhfStabilitySolveOptions scf_opts{};
  scf_opts.metric_relative_threshold = options.metric_relative_threshold;
  scf_opts.scf_energy_tolerance = options.scf_energy_tolerance;
  // HF energy is stationary to first order in occupied-virtual rotations.
  // The following correlation energies are not. Require the physical
  // commutator at the existing tight floor for the default RHF reference,
  // including energy-only displacements and warm starts.
  scf_opts.scf_orthonormal_commutator_tolerance =
      std::min(1.0e-9, std::max(1.0e-12, 0.01 * options.scf_density_tolerance));
  scf_opts.scf_max_iterations = options.scf_max_iterations;
  scf_opts.check_internal_stability = options.enforce_internal_stability;
  scf_opts.follow_instability = options.enforce_internal_stability;
  scf_opts.check_external_stability = options.check_external_stability;
  if (!options.initial_density.empty()) {
    scf_opts.initial_density = &options.initial_density;
  }
  scf_opts.stability = options.stability_options;
  scf_opts.stability.linalg_plan = options.linalg_plan;
  scf_opts.linalg_plan = options.linalg_plan;

  const auto solved = scf::run_df_rhf_with_stability_cpu(obs_system, df_aux_system, scf_opts);
  const std::size_t n_occ = solved.n_occ;
  const std::size_t n_mo = solved.n_mo;
  const std::size_t nbf = solved.nbf;
  if (n_mo <= n_occ) {
    throw std::invalid_argument(
        "OBS has insufficient linearly independent orbitals for virtual space");
  }

  auto one_e = integrals::build_integrals(obs_system, include_derivatives, false);
  std::size_t naux = 0;
  std::vector<double> b_mo;
  integrals::DensityFittingIntegralData df;
  integrals::DensityFittingMetricFactor metric_factor;
  if (include_derivatives) {
    df = integrals::build_density_fitting_integrals(obs_system, df_aux_system, false, 0.0);
    naux = df.naux;
    metric_factor = factor_f12_coulomb_metric(df.metric, naux, options.metric_relative_threshold,
                                              /*retain_eigenpairs=*/false, options.linalg_plan);
    const std::size_t nbf_sq = nbf * nbf;
    std::vector<double> b_tensor(naux * nbf_sq, 0.0);
    if (metric_factor.used_inverse_cholesky) {
      const double* w = metric_factor.inverse_square_root.data();
      for (std::size_t p = 0; p < naux; ++p) {
        const double* wp = w + p * naux;
        double* dst = b_tensor.data() + p * nbf_sq;
        for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
          const double* tc = df.three_center.data() + mn * naux;
          CompensatedDouble acc{};
          for (std::size_t q = 0; q <= p; ++q) {
            if (wp[q] != 0.0) {
              dd_fma(acc, wp[q], tc[q]);
            }
          }
          dst[mn] = acc.hi + acc.lo;
        }
      }
    } else {
      tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, metric_factor.inverse_square_root.data(),
                       df.three_center.data(), b_tensor.data(), 1.0, 0.0, options.linalg_plan);
    }
    b_mo.assign(naux * n_mo * n_mo, 0.0);
    std::vector<double> half(nbf * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_tensor.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, solved.c_mo.data(), half.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, solved.c_mo.data(), half.data(),
                       b_mo.data() + p * n_mo * n_mo, 1.0, 0.0, options.linalg_plan);
    }
  }

  DfRhfResult out;
  out.total_energy = solved.total_energy;
  out.n_occ = n_occ;
  out.n_mo = n_mo;
  out.nbf = nbf;
  out.naux = naux;
  out.iterations = solved.scf_iterations;
  out.stability_restarts = solved.stability_restarts;
  out.metric_relative_threshold = options.metric_relative_threshold;
  out.homo_energy = solved.homo_energy;
  out.lumo_energy = solved.lumo_energy;
  if (options.enforce_internal_stability) {
    out.internal_stability = solved.internal_stability;
  }
  if (solved.external_stability_checked) {
    out.external_stability = solved.external_stability;
  }
  out.mo_coefficients = solved.c_mo;
  out.orbital_energies = solved.eps;
  out.b_mo = std::move(b_mo);
  if (include_derivatives) {
    out.one_e = std::move(one_e);
    out.df = std::move(df);
    out.metric_factor = std::move(metric_factor);
  } else {
    out.one_e.nbf = one_e.nbf;
    out.one_e.overlap = std::move(one_e.overlap);
  }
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

namespace detail {

// Whole-shell auxiliary tile descriptor for budget-adaptive F12 panel construction (#3531).
struct AuxShellTile {
  std::size_t shell_begin{0};
  std::size_t shell_end{0};
  std::size_t row_begin{0};
  std::size_t row_count{0};
};

}  // namespace detail

namespace {

using detail::AuxShellTile;

std::size_t shell_ao_width(const core::Shell& shell, core::BasisRepresentation rep) {
  const std::size_t l = static_cast<std::size_t>(shell.angular_momentum);
  return (rep == core::kSphericalBasis) ? (2 * l + 1) : ((l + 1) * (l + 2) / 2);
}

std::vector<AuxShellTile> plan_auxiliary_shell_tiles(const core::System& aux_system,
                                                     std::size_t n_ri_ao,
                                                     std::size_t host_budget_bytes,
                                                     std::size_t max_aux_tile_rows,
                                                     const char* phase_name) {
  if (aux_system.shells.empty()) {
    throw std::invalid_argument("auxiliary system must contain at least one shell");
  }
  std::size_t total_rows = 0;
  std::size_t widest_shell = 0;
  std::vector<std::size_t> widths;
  widths.reserve(aux_system.shells.size());
  for (const auto& shell : aux_system.shells) {
    const std::size_t w = shell_ao_width(shell, aux_system.basis_representation);
    widths.push_back(w);
    total_rows += w;
    widest_shell = std::max(widest_shell, w);
  }
  const std::size_t bytes_per_row =
      2 * sizeof(double) * n_ri_ao * n_ri_ao;  // AO 3-center panel + staging/pullback copy
  std::size_t row_limit = total_rows;
  if (host_budget_bytes > 0) {
    const std::size_t allowed = (host_budget_bytes / 5) * 4 + ((host_budget_bytes % 5) * 4) / 5;
    const std::size_t min_tile_bytes = bytes_per_row * widest_shell;
    if (min_tile_bytes > allowed) {
      throw HostBudgetCapacityError(phase_name, min_tile_bytes, allowed);
    }
    const std::size_t whole_bytes = bytes_per_row * total_rows;
    if (whole_bytes > allowed) {
      row_limit = std::max(widest_shell, allowed / std::max<std::size_t>(1, bytes_per_row));
    }
  }
  if (max_aux_tile_rows > 0) {
    row_limit = std::min(row_limit, std::max(widest_shell, max_aux_tile_rows));
  }

  std::vector<AuxShellTile> tiles;
  std::size_t s_begin = 0;
  std::size_t r_begin = 0;
  std::size_t r_accum = 0;
  for (std::size_t s = 0; s < aux_system.shells.size(); ++s) {
    const std::size_t w = widths[s];
    if (r_accum > 0 && r_accum + w > row_limit) {
      tiles.push_back(AuxShellTile{s_begin, s, r_begin, r_accum});
      s_begin = s;
      r_begin += r_accum;
      r_accum = 0;
    }
    r_accum += w;
  }
  if (r_accum > 0) {
    tiles.push_back(AuxShellTile{s_begin, aux_system.shells.size(), r_begin, r_accum});
  }
  return tiles;
}

core::System make_aux_tile_system(const core::System& aux_system, const AuxShellTile& tile) {
  core::System sub;
  sub.atoms = aux_system.atoms;
  sub.charge = aux_system.charge;
  sub.multiplicity = aux_system.multiplicity;
  sub.electron_count = aux_system.electron_count;
  sub.basis_representation = aux_system.basis_representation;
  sub.shells.assign(aux_system.shells.begin() + static_cast<std::ptrdiff_t>(tile.shell_begin),
                    aux_system.shells.begin() + static_cast<std::ptrdiff_t>(tile.shell_end));
  return sub;
}

// Single-shell orbital proxy sharing identical nuclear geometry for 2-center auxiliary metric
// evaluation/pullback without ever materializing a full [n_ri_ao^2, n_aux] 3-center panel.
core::System make_single_shell_orbital_proxy(const core::System& obs_system) {
  core::System proxy;
  proxy.atoms = obs_system.atoms;
  proxy.charge = obs_system.charge;
  proxy.multiplicity = obs_system.multiplicity;
  proxy.electron_count = obs_system.electron_count;
  proxy.basis_representation = obs_system.basis_representation;
  proxy.shells.push_back(obs_system.shells.front());
  return proxy;
}

// Double-double arithmetic (Dekker/Veltkamp + FMA) used for condition-gated Ozaki-4
// full-rank CABS overlap cotangent on ill-conditioned diffuse frames (#3531).
struct DoubleDouble {
  double hi{0.0};
  double lo{0.0};
};

inline DoubleDouble dd_two_sum(double a, double b) noexcept {
  const double s = a + b;
  const double v = s - a;
  const double e = (a - (s - v)) + (b - v);
  return {s, e};
}

inline DoubleDouble dd_quick_two_sum(double a, double b) noexcept {
  const double s = a + b;
  return {s, b - (s - a)};
}

inline DoubleDouble dd_two_prod(double a, double b) noexcept {
  const double p = a * b;
  return {p, std::fma(a, b, -p)};
}

inline DoubleDouble dd_add(DoubleDouble a, DoubleDouble b) noexcept {
  const DoubleDouble s = dd_two_sum(a.hi, b.hi);
  const DoubleDouble t = dd_two_sum(a.lo, b.lo);
  const DoubleDouble c = dd_quick_two_sum(s.hi, s.lo + t.hi);
  return dd_quick_two_sum(c.hi, c.lo + t.lo);
}

inline DoubleDouble dd_sub(DoubleDouble a, DoubleDouble b) noexcept {
  return dd_add(a, {-b.hi, -b.lo});
}

inline DoubleDouble dd_mul(DoubleDouble a, DoubleDouble b) noexcept {
  const DoubleDouble p = dd_two_prod(a.hi, b.hi);
  return dd_quick_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

inline DoubleDouble dd_div(DoubleDouble a, DoubleDouble b) noexcept {
  const double q1 = a.hi / b.hi;
  const DoubleDouble r = dd_sub(a, dd_mul({q1, 0.0}, b));
  const double q2 = r.hi / b.hi;
  const DoubleDouble r2 = dd_sub(r, dd_mul({q2, 0.0}, b));
  const double q3 = r2.hi / b.hi;
  const DoubleDouble s = dd_quick_two_sum(q1, q2);
  return dd_add(s, {q3, 0.0});
}

inline DoubleDouble dd_sqrt(DoubleDouble a) noexcept {
  if (a.hi <= 0.0) return {0.0, 0.0};
  const double x = std::sqrt(a.hi);
  const DoubleDouble sq = dd_two_prod(x, x);
  const DoubleDouble diff = dd_sub(a, sq);
  return dd_quick_two_sum(x, diff.hi / (2.0 * x));
}

// Compute Cholesky factor L of symmetric positive-definite A [n, n] in FP64.
bool cholesky_lower_fp64(const std::vector<double>& a, std::size_t n, std::vector<double>& l) {
  l.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double sum = a[i * n + j];
      for (std::size_t k = 0; k < j; ++k) {
        sum -= l[i * n + k] * l[j * n + k];
      }
      if (i == j) {
        if (!std::isfinite(sum) || sum <= 0.0) return false;
        l[i * n + i] = std::sqrt(sum);
      } else {
        l[i * n + j] = sum / l[j * n + j];
      }
    }
  }
  return true;
}

void cholesky_solve_fp64(const std::vector<double>& l, std::size_t n, std::size_t nrhs,
                         const double* rhs, std::vector<double>& out) {
  out.assign(n * nrhs, 0.0);
  for (std::size_t col = 0; col < nrhs; ++col) {
    for (std::size_t i = 0; i < n; ++i) {
      double s = rhs[i * nrhs + col];
      for (std::size_t k = 0; k < i; ++k) s -= l[i * n + k] * out[k * nrhs + col];
      out[i * nrhs + col] = s / l[i * n + i];
    }
    for (std::size_t i = n; i-- > 0;) {
      double s = out[i * nrhs + col];
      for (std::size_t k = i + 1; k < n; ++k) s -= l[k * n + i] * out[k * nrhs + col];
      out[i * nrhs + col] = s / l[i * n + i];
    }
  }
}

// Compensated double-double (Ozaki-4 accuracy class) full-rank CABS overlap cotangent:
//   bar_S = -sym(O bar_C C^T) - 0.5 * C sym(C^T bar_C) C^T,  O = [S_oo^{-1}, 0; 0, 0].
std::vector<double> compute_full_rank_cabs_overlap_cotangent_compensated(
    std::span<const double> overlap_ri, std::size_t n_obs_ao, std::size_t n_ri_ao,
    std::span<const double> cabs_frame, std::span<const double> cabs_frame_bar,
    std::size_t n_cabs) {
  // 1. Double-double Cholesky factorization of S_oo [n_obs_ao, n_obs_ao].
  std::vector<DoubleDouble> l_dd(n_obs_ao * n_obs_ao);
  for (std::size_t i = 0; i < n_obs_ao; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      DoubleDouble sum{0.5 * (overlap_ri[i * n_ri_ao + j] + overlap_ri[j * n_ri_ao + i]), 0.0};
      for (std::size_t k = 0; k < j; ++k) {
        sum = dd_sub(sum, dd_mul(l_dd[i * n_obs_ao + k], l_dd[j * n_obs_ao + k]));
      }
      if (i == j) {
        if (!std::isfinite(sum.hi) || sum.hi <= 0.0) {
          throw std::runtime_error("compensated CABS overlap cotangent encountered non-SPD S_oo");
        }
        l_dd[i * n_obs_ao + i] = dd_sqrt(sum);
      } else {
        l_dd[i * n_obs_ao + j] = dd_div(sum, l_dd[j * n_obs_ao + j]);
      }
    }
  }

  // 2. Solve S_oo * X_obs = bar_C[:obs, :] in double-double [n_obs_ao, n_cabs].
  std::vector<DoubleDouble> x_obs(n_obs_ao * n_cabs);
  for (std::size_t col = 0; col < n_cabs; ++col) {
    for (std::size_t i = 0; i < n_obs_ao; ++i) {
      DoubleDouble s{cabs_frame_bar[i * n_cabs + col], 0.0};
      for (std::size_t k = 0; k < i; ++k) {
        s = dd_sub(s, dd_mul(l_dd[i * n_obs_ao + k], x_obs[k * n_cabs + col]));
      }
      x_obs[i * n_cabs + col] = dd_div(s, l_dd[i * n_obs_ao + i]);
    }
    for (std::size_t i = n_obs_ao; i-- > 0;) {
      DoubleDouble s = x_obs[i * n_cabs + col];
      for (std::size_t k = i + 1; k < n_obs_ao; ++k) {
        s = dd_sub(s, dd_mul(l_dd[k * n_obs_ao + i], x_obs[k * n_cabs + col]));
      }
      x_obs[i * n_cabs + col] = dd_div(s, l_dd[i * n_obs_ao + i]);
    }
  }

  // 3. M = sym(C^T bar_C) [n_cabs, n_cabs] in double-double.
  std::vector<DoubleDouble> m_raw(n_cabs * n_cabs);
  for (std::size_t p = 0; p < n_cabs; ++p) {
    for (std::size_t q = 0; q < n_cabs; ++q) {
      DoubleDouble acc{};
      for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
        acc =
            dd_add(acc, dd_two_prod(cabs_frame[mu * n_cabs + p], cabs_frame_bar[mu * n_cabs + q]));
      }
      m_raw[p * n_cabs + q] = acc;
    }
  }
  std::vector<DoubleDouble> m_sym(n_cabs * n_cabs);
  for (std::size_t p = 0; p < n_cabs; ++p) {
    for (std::size_t q = 0; q < n_cabs; ++q) {
      const DoubleDouble s = dd_add(m_raw[p * n_cabs + q], m_raw[q * n_cabs + p]);
      m_sym[p * n_cabs + q] = {0.5 * s.hi, 0.5 * s.lo};
    }
  }

  // 4. CM = C * M_sym [n_ri_ao, n_cabs] in double-double.
  std::vector<DoubleDouble> cm(n_ri_ao * n_cabs);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    for (std::size_t q = 0; q < n_cabs; ++q) {
      DoubleDouble acc{};
      for (std::size_t p = 0; p < n_cabs; ++p) {
        acc = dd_add(acc, dd_mul({cabs_frame[mu * n_cabs + p], 0.0}, m_sym[p * n_cabs + q]));
      }
      cm[mu * n_cabs + q] = acc;
    }
  }

  // 5. Assemble symmetric bar_S [n_ri_ao, n_ri_ao] in double-double:
  //    bar_S[mu, nu] = -0.5 * (CR[mu, nu] + CR[nu, mu]) - 0.5 * (CM * C^T)[mu, nu]
  //    where CR[mu, nu] = (mu < n_obs_ao) ? (X_obs * C^T)[mu, nu] : 0.
  std::vector<double> bar_s(n_ri_ao * n_ri_ao, 0.0);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    for (std::size_t nu = mu; nu < n_ri_ao; ++nu) {
      DoubleDouble norm_term{};
      for (std::size_t q = 0; q < n_cabs; ++q) {
        norm_term =
            dd_add(norm_term, dd_mul(cm[mu * n_cabs + q], {cabs_frame[nu * n_cabs + q], 0.0}));
      }
      DoubleDouble cr_sum{};
      if (mu < n_obs_ao) {
        for (std::size_t q = 0; q < n_cabs; ++q) {
          cr_sum =
              dd_add(cr_sum, dd_mul(x_obs[mu * n_cabs + q], {cabs_frame[nu * n_cabs + q], 0.0}));
        }
      }
      if (nu < n_obs_ao) {
        for (std::size_t q = 0; q < n_cabs; ++q) {
          cr_sum =
              dd_add(cr_sum, dd_mul(x_obs[nu * n_cabs + q], {cabs_frame[mu * n_cabs + q], 0.0}));
        }
      }
      const DoubleDouble tot = dd_add(cr_sum, norm_term);
      const double val = -0.5 * (tot.hi + tot.lo);
      bar_s[mu * n_ri_ao + nu] = val;
      bar_s[nu * n_ri_ao + mu] = val;
    }
  }
  return bar_s;
}

}  // namespace

namespace detail {

// Forward declaration implemented in f12_molecular_uhf.cpp.
[[nodiscard]] MolecularDfMp2F12Result compute_molecular_df_mp2_f12_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfMp2F12Options& options);

// Derivative-capable preparation bundle holding both the public PreparedMolecularF12State
// and the force-only AO integral values, CABS+ frame factors, and system definitions needed
// for weighted derivative pullback (without retaining coordinate-major DF derivative tensors).
struct FullMolecularF12Bundle {
  PreparedMolecularF12State state;
  bool has_derivatives{false};
  bool separate_jk{false};
  std::size_t n_obs_ao{0};
  std::size_t n_cabs_ao{0};
  std::size_t n_ri_ao{0};
  std::size_t n_mo_obs{0};
  std::size_t ncoord{0};
  double metric_relative_threshold{1.0e-10};
  double ozaki_col_norm_threshold{kOzakiCabsFrameColNormThreshold};
  double ozaki_cond_threshold{kOzakiCabsOverlapCondThreshold};
  std::vector<AuxShellTile> jk_aux_tiles;
  std::vector<AuxShellTile> corr_aux_tiles;
  tensor::CpuLinalgPlan linalg_plan{};
#if GENERATIVEQC_HAS_CUDA
  cuda_ops::MolF12CudaContextPtr cuda_ctx;
#endif

  // Systems and Slater fit retained only when include_derivatives == true so weighted DF
  // derivatives can be contracted directly without coordinate-major derivative tensors.
  core::System obs_system;
  core::System ri_system;
  core::System jk_aux_system;
  core::System df_aux_system;
  integrals::FittedSlater slater{};

  DfRhfResult rhf;
  integrals::IntegralData ri_one_e;
  integrals::DensityFittingIntegralData df_coul_jk;
  integrals::DensityFittingIntegralData df_coul_corr_storage;
  integrals::DensityFittingMetricFactor coul_metric_jk;
  integrals::DensityFittingMetricFactor coul_metric_corr_storage;

  // CABS+ frame intermediates for exact reverse-mode pullback.
  std::vector<double> s_ox;                  // [n_obs_ao, n_cabs_ao]
  std::vector<double> m_proj;                // [n_mo_obs, n_cabs_ao]
  tensor::CpuSymmetricEigenResult cabs_eig;  // eigendecomposition of S_perp [n_cabs_ao, n_cabs_ao]
  std::vector<std::size_t> kept_cabs;
  std::vector<double> v_cabs;    // [n_cabs_ao, n_cabs]
  std::vector<double> mv;        // [n_mo_obs, n_cabs]
  std::vector<double> c_ri;      // [n_ri_ao, n_ri]
  std::vector<double> c_occ_ri;  // [n_ri_ao, n_occ]

  // Correlation Coulomb raw_coulomb_occ [n_aux, n_occ, n_ri] and fit_occ [n_aux, n_occ, n_ri].
  std::vector<double> raw_coulomb_jk_occ;    // [n_aux_jk, n_occ, n_ri]
  std::vector<double> raw_coulomb_corr_occ;  // [n_aux, n_occ, n_ri]

  // Full OBS correlation DF tensors [n_aux, n_mo_obs, n_mo_obs] for CCSD / (T) / V_sp (#3530).
  std::vector<double> raw_coul_obs;
  std::vector<double> obs_three_center_corr;  // [n_obs_ao, n_obs_ao, n_aux] when retained
  std::vector<double> b_mo_corr;
  std::vector<double> fit_coul_obs;

  const integrals::DensityFittingIntegralData& df_coul_corr() const noexcept {
    return separate_jk ? df_coul_corr_storage : df_coul_jk;
  }
  const integrals::DensityFittingMetricFactor& coul_metric_corr() const noexcept {
    return separate_jk ? coul_metric_corr_storage : coul_metric_jk;
  }
};

}  // namespace detail

namespace {

using detail::FullMolecularF12Bundle;

void populate_obs_corr_df_tensors(FullMolecularF12Bundle& bundle, const core::System& obs_system,
                                  const core::System& df_aux_system,
                                  const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_aux = bundle.state.n_aux;
  const std::size_t n_obs_ao = bundle.n_obs_ao;
  const std::size_t n_ri_ao = bundle.n_ri_ao;
  const std::size_t n_mo = bundle.n_mo_obs;
  const auto& df_corr = bundle.df_coul_corr();
  const auto& metric_corr = bundle.coul_metric_corr();
  bundle.raw_coul_obs.assign(n_aux * n_mo * n_mo, 0.0);
  std::vector<double> ao_slice(n_obs_ao * n_obs_ao, 0.0);
  std::vector<double> half(n_obs_ao * n_mo, 0.0);
  if (!df_corr.three_center.empty()) {
#if GENERATIVEQC_HAS_CUDA
    if (bundle.cuda_ctx != nullptr) {
      cuda_ops::transform_obs_3c_cuda(bundle.cuda_ctx.get(), df_corr.three_center, n_ri_ao,
                                      n_obs_ao, n_aux, bundle.state.mo_coefficients_obs, n_mo,
                                      bundle.raw_coul_obs, 0);
    } else
#endif
    {
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
            ao_slice[mu * n_obs_ao + nu] = df_corr.three_center[(mu * n_ri_ao + nu) * n_aux + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo, n_obs_ao, ao_slice.data(),
                         bundle.state.mo_coefficients_obs.data(), half.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_obs_ao, bundle.state.mo_coefficients_obs.data(),
                         half.data(), bundle.raw_coul_obs.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
      }
    }
  } else {
    // Support host_budget_mib / max_aux_tile_rows auxiliary-row tiling for CCSD and triples
    // (#3602 §5.4): stream only OBS-only 3-center tiles [n_obs_ao^2, tile.row_count].
    for (const auto& tile : bundle.corr_aux_tiles) {
      const auto sub_aux = make_aux_tile_system(df_aux_system, tile);
      const auto df_tile =
          integrals::build_density_fitting_integrals(obs_system, sub_aux, false, 0.0);
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_ctx != nullptr) {
        cuda_ops::transform_obs_3c_cuda(bundle.cuda_ctx.get(), df_tile.three_center, n_obs_ao,
                                        n_obs_ao, tile.row_count, bundle.state.mo_coefficients_obs,
                                        n_mo, bundle.raw_coul_obs, tile.row_begin);
      } else
#endif
      {
        for (std::size_t lp = 0; lp < tile.row_count; ++lp) {
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
            for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
              ao_slice[mu * n_obs_ao + nu] =
                  df_tile.three_center[(mu * n_obs_ao + nu) * tile.row_count + lp];
            }
          }
          tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo, n_obs_ao, ao_slice.data(),
                           bundle.state.mo_coefficients_obs.data(), half.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm(
              'T', 'N', n_mo, n_mo, n_obs_ao, bundle.state.mo_coefficients_obs.data(), half.data(),
              bundle.raw_coul_obs.data() + (tile.row_begin + lp) * n_mo * n_mo, 1.0, 0.0, plan);
        }
      }
    }
  }
  bundle.b_mo_corr.assign(n_aux * n_mo * n_mo, 0.0);
  bundle.fit_coul_obs.assign(n_aux * n_mo * n_mo, 0.0);
  const std::size_t n_mo_sq = n_mo * n_mo;
  if (metric_corr.used_inverse_cholesky) {
    // Under ill-conditioned inverse-Cholesky RI metrics (cond(J) ~ 1e10), W = L^{-1}
    // is lower-triangular with O(1e5) entries and uncompensated FP64 BLAS loses ~10
    // digits in W * raw and W^T (W * raw). Accumulate both triangular products in
    // double-double precision with bounded 4 MiB panel scratch, matching
    // apply_coulomb_metric_inverse.
    const double* w = metric_corr.inverse_square_root.data();
    constexpr std::size_t kScratchBytes = 4ULL * 1024ULL * 1024ULL;
    const std::size_t max_block_cols =
        std::max<std::size_t>(1, kScratchBytes / (n_aux * sizeof(CompensatedDouble)));
    std::vector<CompensatedDouble> whitened_blk(n_aux * std::min(n_mo_sq, max_block_cols));
    for (std::size_t c0 = 0; c0 < n_mo_sq; c0 += max_block_cols) {
      const std::size_t blk = std::min(max_block_cols, n_mo_sq - c0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        const double* wp = w + p * n_aux;
        CompensatedDouble* w_row = whitened_blk.data() + p * blk;
        double* b_row = bundle.b_mo_corr.data() + p * n_mo_sq + c0;
        for (std::size_t j = 0; j < blk; ++j) {
          CompensatedDouble acc{};
          const std::size_t c = c0 + j;
          for (std::size_t q = 0; q <= p; ++q) {
            if (wp[q] != 0.0) dd_fma(acc, wp[q], bundle.raw_coul_obs[q * n_mo_sq + c]);
          }
          w_row[j] = acc;
          b_row[j] = acc.hi + acc.lo;
        }
      }
      for (std::size_t q = 0; q < n_aux; ++q) {
        double* fit_row = bundle.fit_coul_obs.data() + q * n_mo_sq + c0;
        for (std::size_t j = 0; j < blk; ++j) {
          CompensatedDouble acc{};
          for (std::size_t p = q; p < n_aux; ++p) {
            const double wpq = w[p * n_aux + q];
            if (wpq != 0.0) {
              const auto& wv = whitened_blk[p * blk + j];
              dd_fma(acc, wpq, wv.hi);
              if (wv.lo != 0.0) dd_fma(acc, wpq, wv.lo);
            }
          }
          fit_row[j] = acc.hi + acc.lo;
        }
      }
    }
  } else
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_ctx != nullptr) {
    cuda_ops::gemm_rm_cuda(bundle.cuda_ctx.get(), false, false, n_aux, n_mo_sq, n_aux,
                           metric_corr.inverse_square_root.data(), bundle.raw_coul_obs.data(),
                           bundle.b_mo_corr.data(), 1.0, 0.0, false);
    cuda_ops::gemm_rm_cuda(bundle.cuda_ctx.get(), true, false, n_aux, n_mo_sq, n_aux,
                           metric_corr.inverse_square_root.data(), bundle.b_mo_corr.data(),
                           bundle.fit_coul_obs.data(), 1.0, 0.0, false);
  } else
#endif
  {
    tensor::cpu_gemm('N', 'N', n_aux, n_mo_sq, n_aux, metric_corr.inverse_square_root.data(),
                     bundle.raw_coul_obs.data(), bundle.b_mo_corr.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_aux, n_mo_sq, n_aux, metric_corr.inverse_square_root.data(),
                     bundle.b_mo_corr.data(), bundle.fit_coul_obs.data(), 1.0, 0.0, plan);
  }
}

FullMolecularF12Bundle build_full_molecular_f12_bundle(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, bool include_derivatives,
    const MolecularDfMp2F12Options& options, bool build_obs_corr_df = false,
    bool retain_local_f12_domain_data = false, bool retain_obs_three_center_corr = false) {
  validate_matching_atoms(obs_system, cabs_system, "CABS");
  validate_matching_atoms(obs_system, df_aux_system, "DF auxiliary");
  integrals::validate_f12_ecp_assignment(obs_system, cabs_system, df_aux_system);
  const bool separate_jk = (options.df_jk_aux_system != nullptr);
  const core::System& jk_aux_system = separate_jk ? *options.df_jk_aux_system : df_aux_system;
  if (separate_jk) {
    validate_matching_atoms(obs_system, jk_aux_system, "DF JK auxiliary");
    integrals::validate_f12_ecp_assignment(obs_system, cabs_system, jk_aux_system);
  }
  if (obs_system.basis_representation != cabs_system.basis_representation) {
    throw std::invalid_argument(
        "OBS and CABS systems must share Cartesian/spherical representation");
  }
  if (!std::isfinite(options.slater_beta) || options.slater_beta <= 0.0) {
    throw std::invalid_argument("slater_beta must be finite and positive");
  }
  if (!std::isfinite(options.metric_relative_threshold) ||
      options.metric_relative_threshold < 0.0 || options.metric_relative_threshold >= 1.0) {
    throw std::invalid_argument("metric_relative_threshold must be finite and in [0, 1)");
  }
  if (!std::isfinite(options.cabs_eigenvalue_threshold) ||
      options.cabs_eigenvalue_threshold < 0.0) {
    throw std::invalid_argument("cabs_eigenvalue_threshold must be finite and non-negative");
  }

  FullMolecularF12Bundle bundle;
  bundle.has_derivatives = include_derivatives;
  bundle.separate_jk = separate_jk;
  bundle.ncoord = obs_system.atoms.size() * 3;
  bundle.metric_relative_threshold = options.metric_relative_threshold;
  bundle.ozaki_col_norm_threshold = options.ozaki_cabs_frame_col_norm_threshold;
  bundle.ozaki_cond_threshold = options.ozaki_cabs_overlap_cond_threshold;
#if GENERATIVEQC_HAS_CUDA
  if (options.use_cuda) {
    bundle.cuda_ctx = cuda_ops::create_mol_f12_cuda_context(options.cuda_device_id,
                                                            options.device_memory_budget_bytes);
  }
#endif

  // Preflight host-budget admission & whole-shell auxiliary tile planning BEFORE constructing
  // any dense [n_ri_ao^2, n_aux] AO panels (#3531).
  const std::size_t preflight_n_ri_ao =
      molecule::ao_count(obs_system) + molecule::ao_count(cabs_system);
  const std::size_t effective_host_budget_bytes =
      resolve_f12_host_budget_bytes(options.host_budget_mib, options.host_memory_budget_bytes);
  bundle.jk_aux_tiles =
      plan_auxiliary_shell_tiles(jk_aux_system, preflight_n_ri_ao, effective_host_budget_bytes,
                                 options.max_aux_tile_rows, "f12_jk_panel");
  bundle.corr_aux_tiles =
      separate_jk ? plan_auxiliary_shell_tiles(df_aux_system, preflight_n_ri_ao,
                                               effective_host_budget_bytes,
                                               options.max_aux_tile_rows, "f12_corr_panel")
                  : bundle.jk_aux_tiles;

  // 1. Run closed-shell DF-RHF on OBS + JK DF auxiliary basis.
  bundle.rhf = run_closed_shell_df_rhf(obs_system, jk_aux_system, include_derivatives, options);
  const std::size_t n_occ = bundle.rhf.n_occ;
  const std::size_t n_mo_obs = bundle.rhf.n_mo;
  const std::size_t n_vir = n_mo_obs - n_occ;
  const std::size_t n_obs_ao = bundle.rhf.nbf;

  // 2. Construct combined OBS + CABS system and orthonormal CABS+ RI frame.
  core::System ri_system = obs_system;
  ri_system.shells.insert(ri_system.shells.end(), cabs_system.shells.begin(),
                          cabs_system.shells.end());
  bundle.ri_one_e = integrals::build_integrals(ri_system, include_derivatives, false);
  const std::size_t n_ri_ao = bundle.ri_one_e.nbf;
  const std::size_t n_cabs_ao = n_ri_ao - n_obs_ao;
  if (n_cabs_ao == 0 && !options.allow_empty_cabs) {
    throw std::invalid_argument("CABS system must provide at least one basis function");
  }
  bundle.n_obs_ao = n_obs_ao;
  bundle.n_cabs_ao = n_cabs_ao;
  bundle.n_ri_ao = n_ri_ao;
  bundle.n_mo_obs = n_mo_obs;

  std::size_t n_cabs = 0;
  std::size_t n_ri = n_mo_obs;
  if (n_cabs_ao > 0) {
    // Extract S_ox [n_obs_ao, n_cabs_ao] and S_xx [n_cabs_ao, n_cabs_ao].
    bundle.s_ox.assign(n_obs_ao * n_cabs_ao, 0.0);
    std::vector<double> s_xx(n_cabs_ao * n_cabs_ao, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
        bundle.s_ox[mu * n_cabs_ao + nu] = bundle.ri_one_e.overlap[mu * n_ri_ao + (n_obs_ao + nu)];
      }
    }
    for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
        s_xx[mu * n_cabs_ao + nu] =
            bundle.ri_one_e.overlap[(n_obs_ao + mu) * n_ri_ao + (n_obs_ao + nu)];
      }
    }

    // Project out OBS span from CABS: M = C_OBS^T S_ox, S_perp = S_xx - M^T M.
    bundle.m_proj.assign(n_mo_obs * n_cabs_ao, 0.0);
    tensor::cpu_gemm('T', 'N', n_mo_obs, n_cabs_ao, n_obs_ao, bundle.rhf.mo_coefficients.data(),
                     bundle.s_ox.data(), bundle.m_proj.data(), 1.0, 0.0, options.linalg_plan);
    std::vector<double> s_perp = s_xx;
    tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs_ao, n_mo_obs, bundle.m_proj.data(),
                     bundle.m_proj.data(), s_perp.data(), -1.0, 1.0, options.linalg_plan);
    for (std::size_t i = 0; i < n_cabs_ao; ++i) {
      for (std::size_t j = i + 1; j < n_cabs_ao; ++j) {
        const double sym = 0.5 * (s_perp[i * n_cabs_ao + j] + s_perp[j * n_cabs_ao + i]);
        s_perp[i * n_cabs_ao + j] = sym;
        s_perp[j * n_cabs_ao + i] = sym;
      }
    }

    bundle.cabs_eig = symmetric_eigen_precise(std::move(s_perp), n_cabs_ao, options.linalg_plan);
    for (std::size_t k = 0; k < n_cabs_ao; ++k) {
      if (bundle.cabs_eig.values[k] > options.cabs_eigenvalue_threshold) {
        bundle.kept_cabs.push_back(k);
      }
    }
    n_cabs = bundle.kept_cabs.size();
    if (n_cabs == 0 && !options.allow_empty_cabs) {
      throw std::runtime_error("no linearly independent CABS functions survived threshold");
    }
    n_ri = n_mo_obs + n_cabs;
  }

  // V [n_cabs_ao, n_cabs] = U_kept * Lambda_kept^{-1/2}, and top block = -C_OBS * M * V.
  std::vector<double> c_cabs_top(n_obs_ao * n_cabs, 0.0);
  if (n_cabs > 0) {
    bundle.v_cabs.assign(n_cabs_ao * n_cabs, 0.0);
    for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
      for (std::size_t col = 0; col < n_cabs; ++col) {
        const std::size_t k = bundle.kept_cabs[col];
        bundle.v_cabs[mu * n_cabs + col] =
            bundle.cabs_eig.vectors[mu * n_cabs_ao + k] / std::sqrt(bundle.cabs_eig.values[k]);
      }
    }
    bundle.mv.assign(n_mo_obs * n_cabs, 0.0);
    tensor::cpu_gemm('N', 'N', n_mo_obs, n_cabs, n_cabs_ao, bundle.m_proj.data(),
                     bundle.v_cabs.data(), bundle.mv.data(), 1.0, 0.0, options.linalg_plan);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_cabs, n_mo_obs, bundle.rhf.mo_coefficients.data(),
                     bundle.mv.data(), c_cabs_top.data(), -1.0, 0.0, options.linalg_plan);
  }

  // Assemble full orthonormal C_RI [n_ri_ao, n_ri] = [ C_OBS, -C_OBS*M*V ; 0, V ].
  bundle.c_ri.assign(n_ri_ao * n_ri, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      bundle.c_ri[mu * n_ri + p] = bundle.rhf.mo_coefficients[mu * n_mo_obs + p];
    }
    for (std::size_t c = 0; c < n_cabs; ++c) {
      bundle.c_ri[mu * n_ri + (n_mo_obs + c)] = c_cabs_top[mu * n_cabs + c];
    }
  }
  for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
    for (std::size_t c = 0; c < n_cabs; ++c) {
      bundle.c_ri[(n_obs_ao + mu) * n_ri + (n_mo_obs + c)] = bundle.v_cabs[mu * n_cabs + c];
    }
  }
  bundle.c_occ_ri.assign(n_ri_ao * n_occ, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      bundle.c_occ_ri[mu * n_occ + i] = bundle.c_ri[mu * n_ri + i];
    }
  }

  // Transform H_core into the extended RI MO basis: H_RI = C_RI^T H_AO C_RI.
  std::vector<double> h_tmp(n_ri_ao * n_ri, 0.0);
  std::vector<double> hcore_ri(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.hcore.data(),
                   bundle.c_ri.data(), h_tmp.data(), 1.0, 0.0, options.linalg_plan);
  tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, bundle.c_ri.data(), h_tmp.data(), hcore_ri.data(),
                   1.0, 0.0, options.linalg_plan);

  // 3. Evaluate value-only JK Coulomb and correlation Coulomb DF integrals in RI space.
  //    When budget-adaptive auxiliary row tiling is active (`tiles.size() > 1`), build the
  //    tiny [n_aux, n_aux] 2-center metric via a 1-shell orbital proxy and stream AO 3-center
  //    panels in whole auxiliary shell tiles so full [n_ri_ao^2, n_aux] is never materialized.
  const core::System proxy_obs = make_single_shell_orbital_proxy(obs_system);
  const bool tile_jk = bundle.jk_aux_tiles.size() > 1;
  std::size_t n_aux_jk = 0;
  std::vector<double> raw_coulomb_all;
  std::vector<double> ao_slice(n_ri_ao * n_ri_ao, 0.0);
  std::vector<double> half_all(n_ri_ao * n_ri, 0.0);

  if (!tile_jk) {
    bundle.df_coul_jk =
        integrals::build_density_fitting_integrals(ri_system, jk_aux_system, false, 0.0);
    n_aux_jk = bundle.df_coul_jk.naux;
    bundle.coul_metric_jk = factor_f12_coulomb_metric(bundle.df_coul_jk.metric, n_aux_jk,
                                                      options.metric_relative_threshold,
                                                      include_derivatives, options.linalg_plan);
    raw_coulomb_all.assign(n_aux_jk * n_ri * n_ri, 0.0);
#if GENERATIVEQC_HAS_CUDA
    if (bundle.cuda_ctx != nullptr) {
      cuda_ops::transform_ri_all_3c_cuda(bundle.cuda_ctx.get(), bundle.df_coul_jk.three_center,
                                         n_ri_ao, n_aux_jk, bundle.c_ri, n_ri, raw_coulomb_all, 0);
    } else
#endif
    {
      for (std::size_t p = 0; p < n_aux_jk; ++p) {
        for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
            ao_slice[mu * n_ri_ao + nu] =
                bundle.df_coul_jk.three_center[(mu * n_ri_ao + nu) * n_aux_jk + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), bundle.c_ri.data(),
                         half_all.data(), 1.0, 0.0, options.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, bundle.c_ri.data(), half_all.data(),
                         raw_coulomb_all.data() + p * n_ri * n_ri, 1.0, 0.0, options.linalg_plan);
      }
    }
  } else {
    auto metric_only =
        integrals::build_density_fitting_integrals(proxy_obs, jk_aux_system, false, 0.0);
    n_aux_jk = metric_only.naux;
    bundle.df_coul_jk.nbf = n_ri_ao;
    bundle.df_coul_jk.naux = n_aux_jk;
    bundle.df_coul_jk.metric = std::move(metric_only.metric);
    bundle.coul_metric_jk = factor_f12_coulomb_metric(bundle.df_coul_jk.metric, n_aux_jk,
                                                      options.metric_relative_threshold,
                                                      include_derivatives, options.linalg_plan);
    raw_coulomb_all.assign(n_aux_jk * n_ri * n_ri, 0.0);
    for (const auto& tile : bundle.jk_aux_tiles) {
      const auto sub_aux = make_aux_tile_system(jk_aux_system, tile);
      const auto df_tile =
          integrals::build_density_fitting_integrals(ri_system, sub_aux, false, 0.0);
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_ctx != nullptr) {
        cuda_ops::transform_ri_all_3c_cuda(bundle.cuda_ctx.get(), df_tile.three_center, n_ri_ao,
                                           tile.row_count, bundle.c_ri, n_ri, raw_coulomb_all,
                                           tile.row_begin);
      } else
#endif
      {
        for (std::size_t lp = 0; lp < tile.row_count; ++lp) {
          for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
            for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
              ao_slice[mu * n_ri_ao + nu] =
                  df_tile.three_center[(mu * n_ri_ao + nu) * tile.row_count + lp];
            }
          }
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), bundle.c_ri.data(),
                           half_all.data(), 1.0, 0.0, options.linalg_plan);
          tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, bundle.c_ri.data(), half_all.data(),
                           raw_coulomb_all.data() + (tile.row_begin + lp) * n_ri * n_ri, 1.0, 0.0,
                           options.linalg_plan);
        }
      }
    }
  }

  bundle.raw_coulomb_jk_occ.assign(n_aux_jk * n_occ * n_ri, 0.0);
  for (std::size_t p = 0; p < n_aux_jk; ++p) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double* src = raw_coulomb_all.data() + (p * n_ri + i) * n_ri;
      std::copy_n(src, n_ri, bundle.raw_coulomb_jk_occ.data() + (p * n_occ + i) * n_ri);
    }
  }
  std::vector<double> fit_occ_jk(n_aux_jk * n_occ * n_ri, 0.0);
  apply_coulomb_metric_inverse(bundle.coul_metric_jk, bundle.raw_coulomb_jk_occ.data(),
                               n_occ * n_ri, fit_occ_jk.data(), 1.0, 0.0, options.linalg_plan);

  // Correlation Coulomb fit (shared with JK when separate_jk is false).
  std::size_t n_aux = n_aux_jk;
  std::vector<std::vector<double>> raw_coulomb_by_occ;
  std::vector<std::vector<double>> fit_by_occ;
  const bool tile_corr = bundle.corr_aux_tiles.size() > 1;
  if (!separate_jk) {
    bundle.raw_coulomb_corr_occ = bundle.raw_coulomb_jk_occ;
    raw_coulomb_by_occ.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
    fit_by_occ.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
    for (std::size_t p = 0; p < n_aux; ++p) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(bundle.raw_coulomb_jk_occ.data() + (p * n_occ + i) * n_ri, n_ri,
                    raw_coulomb_by_occ[i].data() + p * n_ri);
        std::copy_n(fit_occ_jk.data() + (p * n_occ + i) * n_ri, n_ri,
                    fit_by_occ[i].data() + p * n_ri);
      }
    }
  } else {
    if (!tile_corr) {
      bundle.df_coul_corr_storage =
          integrals::build_density_fitting_integrals(ri_system, df_aux_system, false, 0.0);
      n_aux = bundle.df_coul_corr_storage.naux;
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_ctx != nullptr) {
        raw_coulomb_by_occ.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
        cuda_ops::transform_occ_ri_3c_cuda(
            bundle.cuda_ctx.get(), bundle.df_coul_corr_storage.three_center, n_ri_ao, n_aux,
            bundle.c_occ_ri, bundle.c_ri, n_occ, n_ri, raw_coulomb_by_occ, 0);
      } else
#endif
      {
        raw_coulomb_by_occ = transform_occ_ri_three_center(
            bundle.df_coul_corr_storage.three_center, n_ri_ao, n_aux, bundle.c_occ_ri, bundle.c_ri,
            n_occ, n_ri, options.linalg_plan);
      }
    } else {
      auto metric_only =
          integrals::build_density_fitting_integrals(proxy_obs, df_aux_system, false, 0.0);
      n_aux = metric_only.naux;
      bundle.df_coul_corr_storage.nbf = n_ri_ao;
      bundle.df_coul_corr_storage.naux = n_aux;
      bundle.df_coul_corr_storage.metric = std::move(metric_only.metric);
      raw_coulomb_by_occ.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
      for (const auto& tile : bundle.corr_aux_tiles) {
        const auto sub_aux = make_aux_tile_system(df_aux_system, tile);
        const auto df_tile =
            integrals::build_density_fitting_integrals(ri_system, sub_aux, false, 0.0);
#if GENERATIVEQC_HAS_CUDA
        if (bundle.cuda_ctx != nullptr) {
          cuda_ops::transform_occ_ri_3c_cuda(bundle.cuda_ctx.get(), df_tile.three_center, n_ri_ao,
                                             tile.row_count, bundle.c_occ_ri, bundle.c_ri, n_occ,
                                             n_ri, raw_coulomb_by_occ, tile.row_begin);
        } else
#endif
        {
          const auto tile_by_occ = transform_occ_ri_three_center(
              df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri, bundle.c_ri, n_occ,
              n_ri, options.linalg_plan);
          for (std::size_t i = 0; i < n_occ; ++i) {
            std::copy_n(tile_by_occ[i].data(), tile.row_count * n_ri,
                        raw_coulomb_by_occ[i].data() + tile.row_begin * n_ri);
          }
        }
      }
    }
    bundle.coul_metric_corr_storage = factor_f12_coulomb_metric(
        bundle.df_coul_corr_storage.metric, n_aux, options.metric_relative_threshold,
        include_derivatives, options.linalg_plan);
    bundle.raw_coulomb_corr_occ.assign(n_aux * n_occ * n_ri, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(raw_coulomb_by_occ[i].data() + p * n_ri, n_ri,
                    bundle.raw_coulomb_corr_occ.data() + (p * n_occ + i) * n_ri);
      }
    }
    std::vector<double> fit_occ_corr(n_aux * n_occ * n_ri, 0.0);
    apply_coulomb_metric_inverse(bundle.coul_metric_corr_storage,
                                 bundle.raw_coulomb_corr_occ.data(), n_occ * n_ri,
                                 fit_occ_corr.data(), 1.0, 0.0, options.linalg_plan);
    fit_by_occ.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
    for (std::size_t p = 0; p < n_aux; ++p) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(fit_occ_corr.data() + (p * n_occ + i) * n_ri, n_ri,
                    fit_by_occ[i].data() + p * n_ri);
      }
    }
  }

  // Prepare six-Gaussian Slater geminal f(r) = -exp(-beta*r)/beta (Kato cusp slope +1).
  integrals::FittedSlater slater{};
  if (!integrals::make_fitted_slater(
          options.slater_beta, integrals::SlaterFitNormalization::negative_exponential_over_beta,
          slater)) {
    throw std::invalid_argument("failed to construct six-Gaussian Slater geminal fit");
  }

  PreparedMolecularF12State& state = bundle.state;
  state.hf_energy = bundle.rhf.total_energy;
  state.n_occ = n_occ;
  state.n_vir = n_vir;
  state.n_cabs = n_cabs;
  state.n_ri = n_ri;
  state.n_aux = n_aux;
  state.n_aux_jk = n_aux_jk;
  state.n_obs_ao = n_obs_ao;
  state.scf_iterations = bundle.rhf.iterations;
  state.aux_tile_count_jk = bundle.jk_aux_tiles.size();
  state.aux_tile_count_corr = bundle.corr_aux_tiles.size();
  state.used_inverse_cholesky_whitening = bundle.coul_metric_jk.used_inverse_cholesky ||
                                          bundle.coul_metric_corr().used_inverse_cholesky;
  state.jk_metric_condition_number = std::isfinite(bundle.coul_metric_jk.condition_number)
                                         ? std::max(1.0, bundle.coul_metric_jk.condition_number)
                                         : 1.0;
  state.mo_coefficients_obs = bundle.rhf.mo_coefficients;
  state.obs_overlap = bundle.rhf.one_e.overlap;
  state.orbital_energies_obs = bundle.rhf.orbital_energies;
  state.homo_energy = bundle.rhf.homo_energy;
  state.lumo_energy = bundle.rhf.lumo_energy;
  state.stability_restarts = bundle.rhf.stability_restarts;
  state.internal_stability = bundle.rhf.internal_stability;
  state.external_stability = bundle.rhf.external_stability;
  state.hcore_ri = std::move(hcore_ri);
  state.raw_coulomb_all = std::move(raw_coulomb_all);
  state.fit_occ = std::move(fit_occ_jk);
  state.fit_by_occ = std::move(fit_by_occ);
  state.raw_coulomb_by_occ = std::move(raw_coulomb_by_occ);

  // Build and MO-transform each geminal operator one at a time (values only), tiling by whole
  // auxiliary shells whenever host_budget_mib / max_aux_tile_rows requests tiling (#3531).
  auto build_and_transform_geminal = [&](integrals::GeminalProduct op,
                                         std::vector<std::vector<double>>& raw_by_occ_out,
                                         std::vector<double>& metric_out) {
    if (!tile_corr) {
      auto df_op = integrals::build_f12_density_fitting_integrals(ri_system, df_aux_system, op,
                                                                  slater, slater, false);
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_ctx != nullptr) {
        raw_by_occ_out.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
        cuda_ops::transform_occ_ri_3c_cuda(bundle.cuda_ctx.get(), df_op.three_center, n_ri_ao,
                                           n_aux, bundle.c_occ_ri, bundle.c_ri, n_occ, n_ri,
                                           raw_by_occ_out, 0);
      } else
#endif
      {
        raw_by_occ_out =
            transform_occ_ri_three_center(df_op.three_center, n_ri_ao, n_aux, bundle.c_occ_ri,
                                          bundle.c_ri, n_occ, n_ri, options.linalg_plan);
      }
      metric_out = std::move(df_op.metric);
      return;
    }
    auto metric_op = integrals::build_f12_density_fitting_integrals(proxy_obs, df_aux_system, op,
                                                                    slater, slater, false);
    metric_out = std::move(metric_op.metric);
    raw_by_occ_out.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
    for (const auto& tile : bundle.corr_aux_tiles) {
      const auto sub_aux = make_aux_tile_system(df_aux_system, tile);
      const auto df_tile = integrals::build_f12_density_fitting_integrals(ri_system, sub_aux, op,
                                                                          slater, slater, false);
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_ctx != nullptr) {
        cuda_ops::transform_occ_ri_3c_cuda(bundle.cuda_ctx.get(), df_tile.three_center, n_ri_ao,
                                           tile.row_count, bundle.c_occ_ri, bundle.c_ri, n_occ,
                                           n_ri, raw_by_occ_out, tile.row_begin);
      } else
#endif
      {
        const auto tile_by_occ = transform_occ_ri_three_center(
            df_tile.three_center, n_ri_ao, tile.row_count, bundle.c_occ_ri, bundle.c_ri, n_occ,
            n_ri, options.linalg_plan);
        for (std::size_t i = 0; i < n_occ; ++i) {
          std::copy_n(tile_by_occ[i].data(), tile.row_count * n_ri,
                      raw_by_occ_out[i].data() + tile.row_begin * n_ri);
        }
      }
    }
  };
  if (!options.skip_f12_geminals) {
    build_and_transform_geminal(integrals::GeminalProduct::factor, state.raw_f12_by_occ,
                                state.metric_f12);
    build_and_transform_geminal(integrals::GeminalProduct::product, state.raw_f12_squared_by_occ,
                                state.metric_f12_squared);
    build_and_transform_geminal(integrals::GeminalProduct::factor_over_distance,
                                state.raw_f12_over_coulomb_by_occ, state.metric_f12_over_coulomb);
    build_and_transform_geminal(integrals::GeminalProduct::gradient_product,
                                state.raw_double_commutator_by_occ, state.metric_double_commutator);
  }

  bundle.linalg_plan = options.linalg_plan;
  if (build_obs_corr_df) {
    populate_obs_corr_df_tensors(bundle, obs_system, df_aux_system, options.linalg_plan);
    if (retain_obs_three_center_corr && !bundle.df_coul_corr().three_center.empty()) {
      const std::size_t n_obs_ao_b = bundle.n_obs_ao;
      const std::size_t n_ri_ao_b = bundle.n_ri_ao;
      const std::size_t n_aux_b = bundle.state.n_aux;
      const auto& tc = bundle.df_coul_corr().three_center;
      bundle.obs_three_center_corr.assign(n_obs_ao_b * n_obs_ao_b * n_aux_b, 0.0);
      for (std::size_t mu = 0; mu < n_obs_ao_b; ++mu) {
        for (std::size_t nu = 0; nu < n_obs_ao_b; ++nu) {
          std::copy_n(tc.data() + (mu * n_ri_ao_b + nu) * n_aux_b, n_aux_b,
                      bundle.obs_three_center_corr.data() + (mu * n_obs_ao_b + nu) * n_aux_b);
        }
      }
    }
  }
  if (include_derivatives) {
    bundle.obs_system = obs_system;
    bundle.ri_system = std::move(ri_system);
    bundle.jk_aux_system = jk_aux_system;
    bundle.df_aux_system = df_aux_system;
    bundle.slater = slater;
  } else if (!retain_local_f12_domain_data) {
    // Release force-only AO/frame intermediates so energy-only calls retain only `bundle.state`.
    bundle.ri_one_e = {};
    bundle.df_coul_jk = {};
    bundle.df_coul_corr_storage = {};
    bundle.coul_metric_jk = {};
    bundle.coul_metric_corr_storage = {};
    bundle.s_ox.clear();
    bundle.s_ox.shrink_to_fit();
    bundle.m_proj.clear();
    bundle.m_proj.shrink_to_fit();
    bundle.cabs_eig = {};
    bundle.kept_cabs.clear();
    bundle.kept_cabs.shrink_to_fit();
    bundle.v_cabs.clear();
    bundle.v_cabs.shrink_to_fit();
    bundle.mv.clear();
    bundle.mv.shrink_to_fit();
    bundle.c_ri.clear();
    bundle.c_ri.shrink_to_fit();
    bundle.c_occ_ri.clear();
    bundle.c_occ_ri.shrink_to_fit();
    bundle.raw_coulomb_jk_occ.clear();
    bundle.raw_coulomb_jk_occ.shrink_to_fit();
    bundle.raw_coulomb_corr_occ.clear();
    bundle.raw_coulomb_corr_occ.shrink_to_fit();
  } else {
    // Pair-local energy-only F12 needs only c_ri, ri_one_e.overlap, and the correlation Coulomb
    // metric / factor; release unused 3c AO blocks and CABS eigendecomposition intermediates.
    bundle.ri_one_e.hcore.clear();
    bundle.ri_one_e.hcore.shrink_to_fit();
    bundle.df_coul_jk.three_center.clear();
    bundle.df_coul_jk.three_center.shrink_to_fit();
    bundle.df_coul_corr_storage.three_center.clear();
    bundle.df_coul_corr_storage.three_center.shrink_to_fit();
    bundle.s_ox.clear();
    bundle.s_ox.shrink_to_fit();
    bundle.m_proj.clear();
    bundle.m_proj.shrink_to_fit();
    bundle.cabs_eig = {};
    bundle.kept_cabs.clear();
    bundle.kept_cabs.shrink_to_fit();
    bundle.v_cabs.clear();
    bundle.v_cabs.shrink_to_fit();
    bundle.mv.clear();
    bundle.mv.shrink_to_fit();
    bundle.c_occ_ri.clear();
    bundle.c_occ_ri.shrink_to_fit();
    bundle.raw_coulomb_jk_occ.clear();
    bundle.raw_coulomb_jk_occ.shrink_to_fit();
    bundle.raw_coulomb_corr_occ.clear();
    bundle.raw_coulomb_corr_occ.shrink_to_fit();
  }
  return bundle;
}

// Compute exact closed-shell DF-RHF analytic Cartesian nuclear forces (-dE_HF/dR, Eh/bohr)
// using the cutoff-aware truncated Coulomb metric derivative and weighted DF contraction.
std::vector<double> compute_df_rhf_forces(const DfRhfResult& rhf, const core::System& obs_system,
                                          const core::System& jk_aux_system,
                                          const tensor::CpuLinalgPlan& plan) {
  const std::size_t nbf = rhf.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_occ = rhf.n_occ;
  const std::size_t n_mo = rhf.n_mo;
  const std::size_t naux = rhf.naux;
  const std::size_t ncoord = rhf.one_e.nuclear_repulsion_derivative.size();

  // Occupied MO matrix C_o [nbf, n_occ], density D = C_o C_o^T, and Pulay W = C_o eps_o C_o^T.
  std::vector<double> c_occ(nbf * n_occ, 0.0);
  std::vector<double> c_occ_eps(nbf * n_occ, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double c = rhf.mo_coefficients[mu * n_mo + i];
      c_occ[mu * n_occ + i] = c;
      c_occ_eps[mu * n_occ + i] = c * rhf.orbital_energies[i];
    }
  }
  std::vector<double> d_ao(nbf_sq, 0.0);
  std::vector<double> w_ao(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ.data(), c_occ.data(), d_ao.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ_eps.data(), c_occ.data(), w_ao.data(), 1.0, 0.0,
                   plan);

  // Coulomb raw vector t(D)[A] = Tr(D * (..|A)) and fitted vector c(D) = W^T (W t(D)).
  std::vector<double> t_d(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, rhf.df.three_center.data(), d_ao.data(), t_d.data(), 1.0, 0.0,
                   plan);
  std::vector<double> c_d(naux, 0.0);
  apply_coulomb_metric_inverse(rhf.metric_factor, t_d.data(), 1, c_d.data(), 1.0, 0.0, plan);

  // Exchange half-transformed AO-occ 3-center integrals T_occ[A, mu, i] and F_occ = W^T (W T_occ).
  std::vector<double> t_occ(naux * nbf * n_occ, 0.0);
  std::vector<double> ao_slice(nbf_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        ao_slice[mu * nbf + nu] = rhf.df.three_center[(mu * nbf + nu) * naux + a];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ao_slice.data(), c_occ.data(),
                     t_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
  }
  std::vector<double> f_occ(naux * nbf * n_occ, 0.0);
  apply_coulomb_metric_inverse(rhf.metric_factor, t_occ.data(), nbf * n_occ, f_occ.data(), 1.0, 0.0,
                               plan);

  // Build AO-pair weights for d(mu nu|A)/dR and raw J^+ cotangent bar_j_inv for dJ_{AB}/dR.
  // E_HF = E_nuc + 2 Tr(D h) + 2 t(D)^T J^+ t(D) - sum_{i,j} T_oo[.,i,j]^T J^+ T_oo[.,i,j].
  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  std::vector<double> t_oo(naux * n_occ * n_occ, 0.0);
  std::vector<double> f_oo(naux * n_occ * n_occ, 0.0);
  std::vector<double> k_ao_slice(nbf_sq, 0.0);
  std::vector<double> tmp_mo(nbf * n_occ, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    const double* ta = t_occ.data() + a * nbf * n_occ;
    tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, c_occ.data(), ta, t_oo.data() + a * n_occ * n_occ,
                     1.0, 0.0, plan);
    const double* fa = f_occ.data() + a * nbf * n_occ;
    tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, c_occ.data(), fa, f_oo.data() + a * n_occ * n_occ,
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_occ, n_occ, c_occ.data(), f_oo.data() + a * n_occ * n_occ,
                     tmp_mo.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, tmp_mo.data(), c_occ.data(), k_ao_slice.data(), 1.0,
                     0.0, plan);
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      w_3c[mn * naux + a] = 4.0 * c_d[a] * d_ao[mn] - 2.0 * k_ao_slice[mn];
    }
  }
  // Metric pullback:
  // When full-rank, assemble w_metric directly from the already-fitted O(1) vectors c_d = J^{-1}
  // t_d and f_oo = J^{-1} t_oo (w_metric = -2 c_d c_d^T + f_oo f_oo^T) so FP64 rounding in t_d
  // t_d^T / t_oo t_oo^T is never amplified by cond(J)^2 on ill-conditioned Al RI metrics (#3529).
  // For explicitly truncated metrics (effective_rank < naux), use the cutoff-aware spectral VJP.
  std::vector<double> w_metric(naux * naux, 0.0);
  if (rhf.metric_factor.effective_rank == naux && rhf.metric_factor.response_valid) {
    tensor::cpu_gemm('N', 'T', naux, naux, n_occ * n_occ, f_oo.data(), f_oo.data(), w_metric.data(),
                     1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] -= 2.0 * c_d[a] * c_d[b];
      }
    }
  } else {
    std::vector<double> bar_j_inv(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'T', naux, naux, n_occ * n_occ, t_oo.data(), t_oo.data(),
                     bar_j_inv.data(), -1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] += 2.0 * t_d[a] * t_d[b];
      }
    }
    w_metric = coulomb_metric_inverse_pullback(rhf.df.metric, rhf.metric_factor, bar_j_inv,
                                               rhf.metric_relative_threshold, plan);
  }

  const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
      obs_system, jk_aux_system, w_metric, w_3c);

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = rhf.one_e.nuclear_repulsion_derivative[coord] + df_grad[coord];
    const double* dh = rhf.one_e.hcore_derivative.data() + coord * nbf_sq;
    const double* ds = rhf.one_e.overlap_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += 2.0 * d_ao[mn] * dh[mn] - 2.0 * w_ao[mn] * ds[mn];
    }
    forces[coord] = -g;
  }
  return forces;
}

using RiCotangentBundle = MolecularF12RiCotangents;

// Apply RHF 2-electron Fock response G_RHF(P)[p, q] = sum_{rs} [2(pq|rs) - (pr|qs)] P[r, s]
// in the canonical OBS MO basis using the whitened JK DF tensor rhf.b_mo.
std::vector<double> apply_rhf_fock_response_mo(const DfRhfResult& rhf,
                                               const std::vector<double>& p_mo,
                                               const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_mo = rhf.n_mo;
  const std::size_t n_mo_sq = n_mo * n_mo;
  const std::size_t naux = rhf.naux;
  std::vector<double> g_mo(n_mo_sq, 0.0);
  // Coulomb: 2 * sum_A B_A * Tr(B_A * P).
  std::vector<double> aux_v(naux, 0.0);
  tensor::cpu_gemv('N', naux, n_mo_sq, rhf.b_mo.data(), p_mo.data(), aux_v.data(), 2.0, 0.0, plan);
  tensor::cpu_gemv('T', naux, n_mo_sq, rhf.b_mo.data(), aux_v.data(), g_mo.data(), 1.0, 0.0, plan);
  // Exchange: -sum_A B_A * P * B_A.
  std::vector<double> bp(n_mo_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    const double* ba = rhf.b_mo.data() + a * n_mo_sq;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, ba, p_mo.data(), bp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp.data(), ba, g_mo.data(), -1.0, 1.0, plan);
  }
  return g_mo;
}

// Block-structured CPU operator for the CPHF CG loop: evaluates only the vo
// block of G_RHF(sym(X)) where sym(X) = [[0, X^T], [X, 0]] (X is n_vir x n_occ).
// Avoids O(naux * n_mo^3) dense exchange GEMMs in favor of batched O(naux * o * v * (v + 3o))
// BLAS3 contractions:
//   G_vo(X) = 2 * sum_A B_vo[A] * (Tr(B[A] sym(X)))
//           - sum_A (B_vv[A] * X * B_oo[A] + B_vo[A] * (B_vo[A]^T * X)^T).
struct RhfVoFockResponseWorkspace {
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t naux{0};
  std::vector<double> b_oo;      // [naux, n_occ, n_occ]
  std::vector<double> b_vo;      // [naux, n_vir, n_occ]
  std::vector<double> b_vo_sym;  // [naux, n_vir, n_occ] = B[o+a, i] + B[i, o+a]
  std::vector<double> b_vo_t;    // [naux, n_occ, n_vir] = transpose of b_vo per aux
  std::vector<double> b_vv;      // [naux, n_vir, n_vir]
  std::vector<double> aux_q;     // [naux]
  std::vector<double> w_all;     // [naux * n_vir, n_occ] = B_vv * X
  std::vector<double> m_all;     // [naux * n_occ, n_occ] = B_vo^T * X

  void init(const DfRhfResult& rhf) {
    n_occ = rhf.n_occ;
    n_vir = rhf.n_mo - rhf.n_occ;
    naux = rhf.naux;
    const std::size_t n_mo = rhf.n_mo;
    const std::size_t n_mo_sq = n_mo * n_mo;
    const std::size_t oo = n_occ * n_occ;
    const std::size_t ov = n_vir * n_occ;
    const std::size_t vv = n_vir * n_vir;
    b_oo.resize(naux * oo);
    b_vo.resize(naux * ov);
    b_vo_sym.resize(naux * ov);
    b_vo_t.resize(naux * ov);
    b_vv.resize(naux * vv);
    aux_q.resize(naux);
    w_all.resize(naux * ov);
    m_all.resize(naux * oo);
    for (std::size_t q = 0; q < naux; ++q) {
      const double* bq = rhf.b_mo.data() + q * n_mo_sq;
      double* oo_dst = b_oo.data() + q * oo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(bq + i * n_mo, n_occ, oo_dst + i * n_occ);
      }
      double* vo_dst = b_vo.data() + q * ov;
      double* sym_dst = b_vo_sym.data() + q * ov;
      double* vot_dst = b_vo_t.data() + q * ov;
      for (std::size_t a = 0; a < n_vir; ++a) {
        const std::size_t pa = n_occ + a;
        for (std::size_t i = 0; i < n_occ; ++i) {
          const double v_ai = bq[pa * n_mo + i];
          vo_dst[a * n_occ + i] = v_ai;
          sym_dst[a * n_occ + i] = v_ai + bq[i * n_mo + pa];
          vot_dst[i * n_vir + a] = v_ai;
        }
      }
      double* vv_dst = b_vv.data() + q * vv;
      for (std::size_t a = 0; a < n_vir; ++a) {
        std::copy_n(bq + (n_occ + a) * n_mo + n_occ, n_vir, vv_dst + a * n_vir);
      }
    }
  }

  void apply(const std::vector<double>& x_vo, std::vector<double>& g_vo,
             const tensor::CpuLinalgPlan& plan) {
    const std::size_t ov = n_vir * n_occ;
    g_vo.assign(ov, 0.0);
    if (naux == 0 || ov == 0) return;
    // Coulomb: 2 * sum_A B_vo[A] * sum_{b,i} (B[o+b,i] + B[i,o+b]) * X[b,i].
    tensor::cpu_gemv('N', naux, ov, b_vo_sym.data(), x_vo.data(), aux_q.data(), 2.0, 0.0, plan);
    tensor::cpu_gemv('T', naux, ov, b_vo.data(), aux_q.data(), g_vo.data(), 1.0, 0.0, plan);
    // Batched exchange projections across all auxiliary functions:
    //   w_all[q] = B_vv[q] * X  (n_vir x n_occ)
    //   m_all[q] = B_vo[q]^T * X (n_occ x n_occ)
    tensor::cpu_gemm('N', 'N', naux * n_vir, n_occ, n_vir, b_vv.data(), x_vo.data(), w_all.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', naux * n_occ, n_occ, n_vir, b_vo_t.data(), x_vo.data(), m_all.data(),
                     1.0, 0.0, plan);
    const std::size_t oo = n_occ * n_occ;
    for (std::size_t q = 0; q < naux; ++q) {
      tensor::cpu_gemm('N', 'N', n_vir, n_occ, n_occ, w_all.data() + q * ov, b_oo.data() + q * oo,
                       g_vo.data(), -1.0, 1.0, plan);
      tensor::cpu_gemm('N', 'T', n_vir, n_occ, n_occ, b_vo.data() + q * ov, m_all.data() + q * oo,
                       g_vo.data(), -1.0, 1.0, plan);
    }
  }
};

// Contract symmetric AO matrix P_ao with the AO-derivative of Fock_JK(D) = h + 2J(D) - K(D),
// using the cutoff-aware truncated Coulomb metric pullback and weighted DF contraction.
void accumulate_rhf_skeleton_fock_gradient(const DfRhfResult& rhf, const core::System& obs_system,
                                           const core::System& jk_aux_system,
                                           const std::vector<double>& p_ao,
                                           const tensor::CpuLinalgPlan& plan,
                                           std::vector<double>& grad) {
  const std::size_t nbf = rhf.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_occ = rhf.n_occ;
  const std::size_t n_mo = rhf.n_mo;
  const std::size_t naux = rhf.naux;
  const std::size_t ncoord = grad.size();

  std::vector<double> c_occ(nbf * n_occ, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      c_occ[mu * n_occ + i] = rhf.mo_coefficients[mu * n_mo + i];
    }
  }
  std::vector<double> d_ao(nbf_sq, 0.0);
  tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ.data(), c_occ.data(), d_ao.data(), 1.0, 0.0,
                   plan);

  std::vector<double> t_d(naux, 0.0), t_p(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, rhf.df.three_center.data(), d_ao.data(), t_d.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('T', nbf_sq, naux, rhf.df.three_center.data(), p_ao.data(), t_p.data(), 1.0, 0.0,
                   plan);
  std::vector<double> c_d(naux, 0.0), c_p(naux, 0.0);
  apply_coulomb_metric_inverse(rhf.metric_factor, t_d.data(), 1, c_d.data(), 1.0, 0.0, plan);
  apply_coulomb_metric_inverse(rhf.metric_factor, t_p.data(), 1, c_p.data(), 1.0, 0.0, plan);

  // Exchange response: -Tr(P * dK(D)) where K(D)_{mu nu} = sum_{A,B,i} T_{A,mu i} J^+_{AB}
  // T_{B,nu i}.
  std::vector<double> t_occ(naux * nbf * n_occ, 0.0);
  std::vector<double> ao_slice(nbf_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        ao_slice[mu * nbf + nu] = rhf.df.three_center[(mu * nbf + nu) * naux + a];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, ao_slice.data(), c_occ.data(),
                     t_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
  }
  std::vector<double> f_occ(naux * nbf * n_occ, 0.0);
  apply_coulomb_metric_inverse(rhf.metric_factor, t_occ.data(), nbf * n_occ, f_occ.data(), 1.0, 0.0,
                               plan);
  std::vector<double> pf_occ(naux * nbf * n_occ, 0.0);
  std::vector<double> pt_occ(naux * nbf * n_occ, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, p_ao.data(), f_occ.data() + a * nbf * n_occ,
                     pf_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, p_ao.data(), t_occ.data() + a * nbf * n_occ,
                     pt_occ.data() + a * nbf * n_occ, 1.0, 0.0, plan);
  }

  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  std::vector<double> k_slice(nbf_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, pf_occ.data() + a * nbf * n_occ, c_occ.data(),
                     k_slice.data(), 1.0, 0.0, plan);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        const double k_sym = 0.5 * (k_slice[mu * nbf + nu] + k_slice[nu * nbf + mu]);
        w_3c[(mu * nbf + nu) * naux + a] =
            2.0 * (c_d[a] * p_ao[mu * nbf + nu] + c_p[a] * d_ao[mu * nbf + nu]) - 2.0 * k_sym;
      }
    }
  }
  // Metric pullback:
  // When full-rank, assemble w_metric directly from fitted c_d, c_p, f_occ, and
  // f_p_occ = J^{-1} pt_occ to avoid cond(J)^2 rounding amplification on ill-conditioned RI
  // metrics (#3529). For truncated metrics, use the cutoff-aware spectral VJP.
  std::vector<double> w_metric(naux * naux, 0.0);
  if (rhf.metric_factor.effective_rank == naux && rhf.metric_factor.response_valid) {
    std::vector<double> f_p_occ(naux * nbf * n_occ, 0.0);
    apply_coulomb_metric_inverse(rhf.metric_factor, pt_occ.data(), nbf * n_occ, f_p_occ.data(), 1.0,
                                 0.0, plan);
    std::vector<double> ex_w(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ, f_p_occ.data(), f_occ.data(), ex_w.data(),
                     1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] =
            0.5 * (ex_w[a * naux + b] + ex_w[b * naux + a]) - (c_p[a] * c_d[b] + c_d[a] * c_p[b]);
      }
    }
  } else {
    std::vector<double> bar_j_inv(naux * naux, 0.0);
    tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ, pt_occ.data(), t_occ.data(),
                     bar_j_inv.data(), -1.0, 0.0, plan);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] += 2.0 * t_p[a] * t_d[b];
      }
    }
    w_metric = coulomb_metric_inverse_pullback(rhf.df.metric, rhf.metric_factor, bar_j_inv,
                                               rhf.metric_relative_threshold, plan);
  }

  const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
      obs_system, jk_aux_system, w_metric, w_3c);

  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = df_grad[coord];
    const double* dh = rhf.one_e.hcore_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += p_ao[mn] * dh[mn];
    }
    grad[coord] += g;
  }
}

// Pull back a full RI-MO cotangent bundle through extended_df_fock_vjp, coulomb_fit_response,
// AO integral derivatives, CABS+ Daleckii-Krein frame derivative, and RHF CPHF Z-vector.
std::vector<double> pullback_ri_cotangents_to_forces(const FullMolecularF12Bundle& bundle,
                                                     const RiCotangentBundle& cot,
                                                     const tensor::CpuLinalgPlan& plan,
                                                     std::size_t& work_acc,
                                                     bool* used_ozaki_out = nullptr) {
  const auto& st = bundle.state;
  const std::size_t n_occ = st.n_occ;
  const std::size_t n_vir = st.n_vir;
  const std::size_t n_cabs = st.n_cabs;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = st.n_ri;
  const std::size_t n_aux = st.n_aux;
  const std::size_t n_aux_jk = st.n_aux_jk;
  const std::size_t n_obs_ao = bundle.n_obs_ao;
  const std::size_t n_cabs_ao = bundle.n_cabs_ao;
  const std::size_t n_ri_ao = bundle.n_ri_ao;
  const std::size_t n_mo_obs = bundle.n_mo_obs;
  const std::size_t ncoord = bundle.ncoord;

  const bool use_compensated = bundle.state.used_inverse_cholesky_whitening;
  ScopedMolLinalgPlan scoped_plan(plan, use_compensated);
  namespace cabs_aot = generativeqc::f12::cabs_generated;
  namespace fit_aot = generativeqc::f12::coulomb_fit_aot;

  // Step 1: Pull back bar_fock through build-time AOT extended_df_fock_vjp and bar_exchange.
  std::vector<double> bar_hcore_ri;
  std::vector<double> bar_fit_jk;
  std::vector<double> bar_raw_coul_jk_all;
#if GENERATIVEQC_HAS_CUDA
  if (bundle.cuda_ctx != nullptr && !use_compensated) {
    cuda_ops::extended_df_fock_vjp_cuda(bundle.cuda_ctx.get(), n_occ, n_ext, n_aux_jk, cot.bar_fock,
                                        st.fit_occ, st.raw_coulomb_all, bar_hcore_ri, bar_fit_jk,
                                        bar_raw_coul_jk_all, work_acc);
  } else
#endif
  {
    std::vector<double> fock_vjp_arena(
        cabs_aot::extended_df_fock_vjp_arena_elements(n_occ, n_ext, n_aux_jk), 0.0);
    cabs_aot::extended_df_fock_vjp_Inputs fv_in{};
    fv_in.bar_fock = cot.bar_fock.data();
    fv_in.fit = st.fit_occ.data();
    fv_in.raw_coulomb_all = st.raw_coulomb_all.data();
    const auto fv_out =
        cabs_aot::run_extended_df_fock_vjp_cpu(n_occ, n_ext, n_aux_jk, fv_in, fock_vjp_arena.data(),
                                               fock_vjp_arena.size(), &dispatch_mol_gemm);
    work_acc += cabs_aot::extended_df_fock_vjp_contraction_work(n_occ, n_ext, n_aux_jk);

    bar_hcore_ri.assign(fv_out.bar_hcore, fv_out.bar_hcore + n_ri * n_ri);
    bar_fit_jk.assign(fv_out.bar_fit, fv_out.bar_fit + n_aux_jk * n_occ * n_ri);
    bar_raw_coul_jk_all.assign(fv_out.bar_raw_coulomb_all,
                               fv_out.bar_raw_coulomb_all + n_aux_jk * n_ri * n_ri);
  }

  // Pull back bar_exchange: exchange[p, q] = sum_{A, i} fit_jk[A, i, p] * raw_coul_jk_all[A, i, q].
  {
    const std::size_t ao_dim = n_aux_jk * n_occ;
    std::vector<double> raw_jk_occ(ao_dim * n_ri, 0.0);
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(st.raw_coulomb_all.data() + (a * n_ri + i) * n_ri, n_ri,
                    raw_jk_occ.data() + (a * n_occ + i) * n_ri);
      }
    }
    tensor::cpu_gemm('N', 'T', ao_dim, n_ri, n_ri, raw_jk_occ.data(), cot.bar_exchange.data(),
                     bar_fit_jk.data(), 1.0, 1.0, plan);
    std::vector<double> bar_raw_jk_occ_ex(ao_dim * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', ao_dim, n_ri, n_ri, st.fit_occ.data(), cot.bar_exchange.data(),
                     bar_raw_jk_occ_ex.data(), 1.0, 0.0, plan);
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        double* dst = bar_raw_coul_jk_all.data() + (a * n_ri + i) * n_ri;
        const double* src = bar_raw_jk_occ_ex.data() + (a * n_occ + i) * n_ri;
        for (std::size_t q = 0; q < n_ri; ++q) {
          dst[q] += src[q];
        }
      }
    }
  }

  // Step 2: Pull back JK and correlation Coulomb fits via build-time AOT coulomb_fit_response,
  // upgrading the metric pullback to the cutoff-aware symmetric-matrix VJP whenever the fixed
  // relative spectral cutoff discarded any positive metric modes.
  auto apply_cutoff_metric_pullback_if_truncated =
      [&](const integrals::DensityFittingIntegralData& df_coul,
          const integrals::DensityFittingMetricFactor& metric_factor,
          const std::vector<double>& bar_fit, const std::vector<double>& raw_coul, std::size_t n_a,
          std::size_t pairs, std::vector<double>& bar_metric) {
        if (metric_factor.effective_rank >= n_a) {
          return;
        }
        std::vector<double> j_inv(n_a * n_a, 0.0);
        tensor::cpu_gemm('T', 'N', n_a, n_a, n_a, metric_factor.inverse_square_root.data(),
                         metric_factor.inverse_square_root.data(), j_inv.data(), 1.0, 0.0, plan);
        std::vector<double> bar_j_inv(n_a * n_a, 0.0);
        tensor::cpu_gemm('N', 'T', n_a, n_a, pairs, bar_fit.data(), raw_coul.data(),
                         bar_j_inv.data(), 1.0, 0.0, plan);
        bar_metric = integrals::density_fitting_metric_response(
            df_coul.metric, j_inv, bar_j_inv, n_a, bundle.metric_relative_threshold,
            tensor::SymmetricMatrixFunction::pseudoinverse);
      };

  std::vector<double> bar_metric_jk(n_aux_jk * n_aux_jk, 0.0);
  {
    const std::size_t pairs = n_occ * n_ri;
    std::vector<double> three_c_bar;
#if GENERATIVEQC_HAS_CUDA
    if (bundle.cuda_ctx != nullptr && !use_compensated) {
      cuda_ops::coulomb_fit_response_cuda(bundle.cuda_ctx.get(), n_aux_jk, pairs, bar_fit_jk,
                                          bundle.coul_metric_jk.inverse_square_root,
                                          bundle.raw_coulomb_jk_occ, bar_metric_jk, three_c_bar,
                                          work_acc);
    } else
#endif
    {
      std::vector<double> fit_arena(fit_aot::coulomb_fit_response_arena_elements(n_aux_jk, pairs),
                                    0.0);
      fit_aot::coulomb_fit_response_Inputs cf_in{};
      cf_in.fit_bar = bar_fit_jk.data();
      cf_in.metric_whitener = bundle.coul_metric_jk.inverse_square_root.data();
      cf_in.three_center = bundle.raw_coulomb_jk_occ.data();
      const auto cf_out = fit_aot::run_coulomb_fit_response_cpu(
          n_aux_jk, pairs, cf_in, fit_arena.data(), fit_arena.size(), &dispatch_mol_gemm);
      work_acc += fit_aot::coulomb_fit_response_contraction_work(n_aux_jk, pairs);
      std::copy_n(cf_out.metric_bar, n_aux_jk * n_aux_jk, bar_metric_jk.begin());
      three_c_bar.assign(cf_out.three_center_bar, cf_out.three_center_bar + n_aux_jk * pairs);
    }
    apply_cutoff_metric_pullback_if_truncated(bundle.df_coul_jk, bundle.coul_metric_jk, bar_fit_jk,
                                              bundle.raw_coulomb_jk_occ, n_aux_jk, pairs,
                                              bar_metric_jk);
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        double* dst = bar_raw_coul_jk_all.data() + (a * n_ri + i) * n_ri;
        const double* src = three_c_bar.data() + (a * n_occ + i) * n_ri;
        for (std::size_t q = 0; q < n_ri; ++q) {
          dst[q] += src[q];
        }
      }
    }
  }

  std::vector<double> bar_raw_coul_corr = cot.bar_raw_coul_corr;
  std::vector<double> bar_metric_corr(n_aux * n_aux, 0.0);
  if (!cot.bar_fit_corr.empty() && std::any_of(cot.bar_fit_corr.begin(), cot.bar_fit_corr.end(),
                                               [](double x) { return x != 0.0; })) {
    const std::size_t pairs = n_occ * n_ri;
    std::vector<double> three_c_bar;
#if GENERATIVEQC_HAS_CUDA
    if (bundle.cuda_ctx != nullptr && !use_compensated) {
      cuda_ops::coulomb_fit_response_cuda(bundle.cuda_ctx.get(), n_aux, pairs, cot.bar_fit_corr,
                                          bundle.coul_metric_corr().inverse_square_root,
                                          bundle.raw_coulomb_corr_occ, bar_metric_corr, three_c_bar,
                                          work_acc);
    } else
#endif
    {
      std::vector<double> fit_arena(fit_aot::coulomb_fit_response_arena_elements(n_aux, pairs),
                                    0.0);
      fit_aot::coulomb_fit_response_Inputs cf_in{};
      cf_in.fit_bar = cot.bar_fit_corr.data();
      cf_in.metric_whitener = bundle.coul_metric_corr().inverse_square_root.data();
      cf_in.three_center = bundle.raw_coulomb_corr_occ.data();
      const auto cf_out = fit_aot::run_coulomb_fit_response_cpu(
          n_aux, pairs, cf_in, fit_arena.data(), fit_arena.size(), &dispatch_mol_gemm);
      work_acc += fit_aot::coulomb_fit_response_contraction_work(n_aux, pairs);
      std::copy_n(cf_out.metric_bar, n_aux * n_aux, bar_metric_corr.begin());
      three_c_bar.assign(cf_out.three_center_bar, cf_out.three_center_bar + n_aux * pairs);
    }
    apply_cutoff_metric_pullback_if_truncated(bundle.df_coul_corr(), bundle.coul_metric_corr(),
                                              cot.bar_fit_corr, bundle.raw_coulomb_corr_occ, n_aux,
                                              pairs, bar_metric_corr);
    if (bar_raw_coul_corr.empty()) bar_raw_coul_corr.assign(n_aux * pairs, 0.0);
    for (std::size_t k = 0; k < bar_raw_coul_corr.size(); ++k) {
      bar_raw_coul_corr[k] += three_c_bar[k];
    }
  }

  // Step 3: Pull back MO integral cotangents to AO nuclear derivatives and bar_c_ri [n_ri_ao,
  // n_ri]. All Coulomb and geminal DF nuclear derivatives are contracted directly without
  // materializing coordinate-major DF derivative tensors.
  std::vector<double> grad(ncoord, 0.0);
  std::vector<double> bar_c_ri(n_ri_ao * n_ri, 0.0);

  auto any_nonzero = [](const std::vector<double>& v) {
    return std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; });
  };

  // 3a. H_core_ri = C_ri^T H_ao C_ri.
  {
    std::vector<double> bar_h_sym(n_ri * n_ri, 0.0);
    for (std::size_t p = 0; p < n_ri; ++p) {
      for (std::size_t q = 0; q < n_ri; ++q) {
        bar_h_sym[p * n_ri + q] = bar_hcore_ri[p * n_ri + q] + bar_hcore_ri[q * n_ri + p];
      }
    }
    std::vector<double> h_c(n_ri_ao * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.hcore.data(),
                     bundle.c_ri.data(), h_c.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, h_c.data(), bar_h_sym.data(), bar_c_ri.data(),
                     1.0, 1.0, plan);

    std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
    std::vector<double> bar_h_ao(n_ri_ao * n_ri_ao, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, bundle.c_ri.data(), bar_hcore_ri.data(),
                     tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp.data(), bundle.c_ri.data(),
                     bar_h_ao.data(), 1.0, 0.0, plan);
    const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* dh = bundle.ri_one_e.hcore_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < n_ri_ao_sq; ++k) {
        acc += bar_h_ao[k] * dh[k];
      }
      grad[coord] += acc;
    }
  }

  const core::System proxy_obs = make_single_shell_orbital_proxy(bundle.obs_system);
  const std::size_t proxy_nbf = molecule::ao_count(proxy_obs);
  const std::size_t proxy_nbf_sq = proxy_nbf * proxy_nbf;
  const bool tile_jk = bundle.jk_aux_tiles.size() > 1;
  const bool tile_corr = bundle.corr_aux_tiles.size() > 1;

  // 3b. Full-RI JK Coulomb pullback (metric + 3-center via weighted DF derivative contraction,
  //     streaming by whole auxiliary shell tiles when tiled).
  if (any_nonzero(bar_metric_jk) || any_nonzero(bar_raw_coul_jk_all)) {
    const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
    std::vector<double> ao_slice(n_ri_ao_sq, 0.0);
    std::vector<double> ao_c(n_ri_ao * n_ri, 0.0);
    std::vector<double> bar_sym(n_ri * n_ri, 0.0);
    std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
    std::vector<double> bar_ao_slice(n_ri_ao_sq, 0.0);

    auto accumulate_jk_tile = [&](const std::vector<double>& ao_3c, std::size_t row_begin,
                                  std::size_t row_count, std::vector<double>& bar_3c_ao_tile) {
#if GENERATIVEQC_HAS_CUDA
      if (bundle.cuda_ctx != nullptr) {
        cuda_ops::pullback_jk_3c_tile_cuda(bundle.cuda_ctx.get(), ao_3c, bar_raw_coul_jk_all,
                                           row_begin, row_count, n_ri_ao, n_ri, bundle.c_ri,
                                           bar_c_ri, bar_3c_ao_tile);
        return;
      }
#endif
      bar_3c_ao_tile.assign(n_ri_ao_sq * row_count, 0.0);
      for (std::size_t la = 0; la < row_count; ++la) {
        const std::size_t a = row_begin + la;
        const double* bm = bar_raw_coul_jk_all.data() + a * n_ri * n_ri;
        for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
            ao_slice[mu * n_ri_ao + nu] = ao_3c[(mu * n_ri_ao + nu) * row_count + la];
          }
        }
        for (std::size_t p = 0; p < n_ri; ++p) {
          for (std::size_t q = 0; q < n_ri; ++q) {
            bar_sym[p * n_ri + q] = bm[p * n_ri + q] + bm[q * n_ri + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), bundle.c_ri.data(),
                         ao_c.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, ao_c.data(), bar_sym.data(),
                         bar_c_ri.data(), 1.0, 1.0, plan);

        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, bundle.c_ri.data(), bm, tmp.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp.data(), bundle.c_ri.data(),
                         bar_ao_slice.data(), 1.0, 0.0, plan);
        for (std::size_t mn = 0; mn < n_ri_ao_sq; ++mn) {
          bar_3c_ao_tile[mn * row_count + la] = bar_ao_slice[mn];
        }
      }
    };

    if (!tile_jk) {
      std::vector<double> bar_3c_ao;
      accumulate_jk_tile(bundle.df_coul_jk.three_center, 0, n_aux_jk, bar_3c_ao);
      const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
          bundle.ri_system, bundle.jk_aux_system, bar_metric_jk, bar_3c_ao);
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        grad[coord] += df_grad[coord];
      }
    } else {
      if (any_nonzero(bar_metric_jk)) {
        const std::vector<double> zero_3c_proxy(proxy_nbf_sq * n_aux_jk, 0.0);
        const auto m_grad = integrals::contract_weighted_density_fitting_derivative(
            proxy_obs, bundle.jk_aux_system, bar_metric_jk, zero_3c_proxy);
        for (std::size_t coord = 0; coord < ncoord; ++coord) {
          grad[coord] += m_grad[coord];
        }
      }
      if (any_nonzero(bar_raw_coul_jk_all)) {
        for (const auto& tile : bundle.jk_aux_tiles) {
          const auto sub_aux = make_aux_tile_system(bundle.jk_aux_system, tile);
          const auto df_tile =
              integrals::build_density_fitting_integrals(bundle.ri_system, sub_aux, false, 0.0);
          std::vector<double> bar_3c_ao_tile;
          accumulate_jk_tile(df_tile.three_center, tile.row_begin, tile.row_count, bar_3c_ao_tile);
          const std::vector<double> zero_metric_tile(tile.row_count * tile.row_count, 0.0);
          const auto t_grad = integrals::contract_weighted_density_fitting_derivative(
              bundle.ri_system, sub_aux, zero_metric_tile, bar_3c_ao_tile);
          for (std::size_t coord = 0; coord < ncoord; ++coord) {
            grad[coord] += t_grad[coord];
          }
        }
      }
    }
  }

  // 3c. Helper to accumulate MO-coefficient cotangent bar_c_ri and AO 3-center weights from
  //     occupied-left 3-center cotangents: T_occ[A, i, p] = (C_occ_ri^T AO[A] C_ri)[i, p].
  auto build_occ_3c_pullback_tile = [&](const std::vector<double>& bar_t_occ,
                                        const std::vector<double>& ao_three_center,
                                        std::size_t row_begin, std::size_t row_count,
                                        std::vector<double>& bar_3c_ao_out) {
#if GENERATIVEQC_HAS_CUDA
    if (bundle.cuda_ctx != nullptr) {
      cuda_ops::pullback_occ_3c_tile_cuda(bundle.cuda_ctx.get(), ao_three_center, bar_t_occ,
                                          row_begin, row_count, n_ri_ao, n_occ, n_ri,
                                          bundle.c_occ_ri, bundle.c_ri, bar_c_ri, bar_3c_ao_out);
      return;
    }
#endif
    const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
    std::vector<double> ao_slice(n_ri_ao_sq, 0.0);
    std::vector<double> ao_c_ri(n_ri_ao * n_ri, 0.0);
    std::vector<double> ao_c_occ(n_ri_ao * n_occ, 0.0);
    std::vector<double> bar_c_occ_add(n_ri_ao * n_occ, 0.0);
    std::vector<double> tmp_occ_ao(n_ri_ao * n_ri, 0.0);
    std::vector<double> bar_ao_slice(n_ri_ao_sq, 0.0);
    bar_3c_ao_out.assign(n_ri_ao_sq * row_count, 0.0);

    for (std::size_t la = 0; la < row_count; ++la) {
      const std::size_t a = row_begin + la;
      const double* bt = bar_t_occ.data() + a * n_occ * n_ri;
      for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
          ao_slice[mu * n_ri_ao + nu] = ao_three_center[(mu * n_ri_ao + nu) * row_count + la];
        }
      }
      // bar_c_occ += AO[A] * C_ri * bt^T
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), bundle.c_ri.data(),
                       ao_c_ri.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_ri_ao, n_occ, n_ri, ao_c_ri.data(), bt, bar_c_occ_add.data(),
                       1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          bar_c_ri[mu * n_ri + i] += bar_c_occ_add[mu * n_occ + i];
        }
      }
      // bar_c_ri += AO[A] * C_occ_ri * bt
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_occ, n_ri_ao, ao_slice.data(), bundle.c_occ_ri.data(),
                       ao_c_occ.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_occ, ao_c_occ.data(), bt, bar_c_ri.data(), 1.0,
                       1.0, plan);

      // bar_ao_slice = C_occ_ri * bt * C_ri^T
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_occ, bundle.c_occ_ri.data(), bt,
                       tmp_occ_ao.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp_occ_ao.data(), bundle.c_ri.data(),
                       bar_ao_slice.data(), 1.0, 0.0, plan);
      for (std::size_t mn = 0; mn < n_ri_ao_sq; ++mn) {
        bar_3c_ao_out[mn * row_count + la] = bar_ao_slice[mn];
      }
    }
  };

  // Correlation Coulomb pullback (occupied RI + optional full-OBS CCSD/(T)/V_sp DF tensors,
  // tiled over whole auxiliary shells when host_budget_mib / max_aux_tile_rows is active).
  const std::size_t obs_mo_sq = n_mo_obs * n_mo_obs;
  std::vector<double> bar_raw_obs_total;
  const bool has_bar_b_mo = !cot.bar_b_mo_corr.empty() && any_nonzero(cot.bar_b_mo_corr);
  const bool has_bar_fit_obs = !cot.bar_fit_coul_obs.empty() && any_nonzero(cot.bar_fit_coul_obs);
  const bool has_bar_raw_obs = !cot.bar_raw_coul_obs.empty() && any_nonzero(cot.bar_raw_coul_obs);
  if (has_bar_b_mo || has_bar_fit_obs || has_bar_raw_obs) {
    if (bundle.raw_coul_obs.size() != n_aux * obs_mo_sq) {
      throw std::logic_error(
          "OBS correlation DF pullback requested without prepared OBS DF tensors");
    }
    bar_raw_obs_total.assign(n_aux * obs_mo_sq, 0.0);
    if (has_bar_raw_obs) {
      for (std::size_t k = 0; k < bar_raw_obs_total.size(); ++k) {
        bar_raw_obs_total[k] += cot.bar_raw_coul_obs[k];
      }
    }
    const auto& metric_corr = bundle.coul_metric_corr();
    if (has_bar_b_mo) {
      tensor::cpu_gemm('T', 'N', n_aux, obs_mo_sq, n_aux, metric_corr.inverse_square_root.data(),
                       cot.bar_b_mo_corr.data(), bar_raw_obs_total.data(), 1.0, 1.0, plan);
      std::vector<double> dm;
      if (metric_corr.used_inverse_cholesky) {
        std::vector<double> m_mat(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, cot.bar_b_mo_corr.data(),
                         bundle.b_mo_corr.data(), m_mat.data(), 1.0, 0.0, plan);
        dm = coulomb_metric_cholesky_gram_pullback(metric_corr, m_mat, plan);
      } else {
        std::vector<double> bar_w(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, cot.bar_b_mo_corr.data(),
                         bundle.raw_coul_obs.data(), bar_w.data(), 1.0, 0.0, plan);
        dm = coulomb_metric_whitener_pullback(bundle.df_coul_corr().metric, metric_corr, bar_w,
                                              bundle.metric_relative_threshold, plan);
      }
      for (std::size_t k = 0; k < bar_metric_corr.size(); ++k) {
        bar_metric_corr[k] += dm[k];
      }
    }
    if (has_bar_fit_obs) {
      if (metric_corr.effective_rank == n_aux && metric_corr.response_valid) {
        std::vector<double> bar_raw_fit(n_aux * obs_mo_sq, 0.0);
        apply_coulomb_metric_inverse(metric_corr, cot.bar_fit_coul_obs.data(), obs_mo_sq,
                                     bar_raw_fit.data(), 1.0, 0.0, plan);
        for (std::size_t k = 0; k < bar_raw_obs_total.size(); ++k) {
          bar_raw_obs_total[k] += bar_raw_fit[k];
        }
        std::vector<double> w_fit(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_raw_fit.data(),
                         bundle.fit_coul_obs.data(), w_fit.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_aux; ++a) {
          for (std::size_t b = 0; b < n_aux; ++b) {
            bar_metric_corr[a * n_aux + b] -= 0.5 * (w_fit[a * n_aux + b] + w_fit[b * n_aux + a]);
          }
        }
      } else {
        apply_coulomb_metric_inverse(metric_corr, cot.bar_fit_coul_obs.data(), obs_mo_sq,
                                     bar_raw_obs_total.data(), 1.0, 1.0, plan);
        std::vector<double> bar_j_inv(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, cot.bar_fit_coul_obs.data(),
                         bundle.raw_coul_obs.data(), bar_j_inv.data(), 1.0, 0.0, plan);
        const auto dm =
            coulomb_metric_inverse_pullback(bundle.df_coul_corr().metric, metric_corr, bar_j_inv,
                                            bundle.metric_relative_threshold, plan);
        for (std::size_t k = 0; k < bar_metric_corr.size(); ++k) {
          bar_metric_corr[k] += dm[k];
        }
      }
    }
  }

  auto accumulate_obs_3c_pullback_tile = [&](const std::vector<double>& ao_3c_tile,
                                             std::size_t row_begin, std::size_t row_count,
                                             std::vector<double>& bar_3c_ao_out) {
#if GENERATIVEQC_HAS_CUDA
    if (bundle.cuda_ctx != nullptr) {
      cuda_ops::pullback_obs_3c_tile_cuda(
          bundle.cuda_ctx.get(), ao_3c_tile, bar_raw_obs_total, row_begin, row_count, n_ri_ao,
          n_obs_ao, n_mo_obs, bundle.rhf.mo_coefficients, n_ri, bar_c_ri, bar_3c_ao_out);
      return;
    }
#endif
    std::vector<double> ao_obs(n_obs_ao * n_obs_ao, 0.0);
    std::vector<double> ao_c(n_obs_ao * n_mo_obs, 0.0);
    std::vector<double> bar_sym(obs_mo_sq, 0.0);
    std::vector<double> bar_c_obs_add(n_obs_ao * n_mo_obs, 0.0);
    std::vector<double> tmp_mo_ao(n_obs_ao * n_mo_obs, 0.0);
    std::vector<double> bar_ao_obs(n_obs_ao * n_obs_ao, 0.0);
    for (std::size_t la = 0; la < row_count; ++la) {
      const std::size_t a = row_begin + la;
      const double* bm = bar_raw_obs_total.data() + a * obs_mo_sq;
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
          ao_obs[mu * n_obs_ao + nu] = ao_3c_tile[(mu * n_ri_ao + nu) * row_count + la];
        }
      }
      for (std::size_t p = 0; p < n_mo_obs; ++p) {
        for (std::size_t q = 0; q < n_mo_obs; ++q) {
          bar_sym[p * n_mo_obs + q] = bm[p * n_mo_obs + q] + bm[q * n_mo_obs + p];
        }
      }
      tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_obs_ao, ao_obs.data(),
                       bundle.rhf.mo_coefficients.data(), ao_c.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, ao_c.data(), bar_sym.data(),
                       bar_c_obs_add.data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t p = 0; p < n_mo_obs; ++p) {
          bar_c_ri[mu * n_ri + p] += bar_c_obs_add[mu * n_mo_obs + p];
        }
      }
      tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, bundle.rhf.mo_coefficients.data(),
                       bm, tmp_mo_ao.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_mo_obs, tmp_mo_ao.data(),
                       bundle.rhf.mo_coefficients.data(), bar_ao_obs.data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
          bar_3c_ao_out[(mu * n_ri_ao + nu) * row_count + la] += bar_ao_obs[mu * n_obs_ao + nu];
        }
      }
    }
  };

  if (!cot.bar_metric_corr_extra.empty()) {
    if (cot.bar_metric_corr_extra.size() != n_aux * n_aux) {
      throw std::invalid_argument(
          "MolecularF12RiCotangents::bar_metric_corr_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
      bar_metric_corr[k] += cot.bar_metric_corr_extra[k];
    }
  }

  const bool has_bar_3c_obs_ao =
      !cot.bar_3c_obs_ao_extra.empty() && any_nonzero(cot.bar_3c_obs_ao_extra);
  if (has_bar_3c_obs_ao && cot.bar_3c_obs_ao_extra.size() != n_obs_ao * n_obs_ao * n_aux) {
    throw std::invalid_argument(
        "MolecularF12RiCotangents::bar_3c_obs_ao_extra has unexpected size");
  }

  if (any_nonzero(bar_metric_corr) || any_nonzero(bar_raw_coul_corr) ||
      !bar_raw_obs_total.empty() || has_bar_3c_obs_ao) {
    if (!tile_corr) {
      std::vector<double> bar_3c_ao(n_ri_ao * n_ri_ao * n_aux, 0.0);
      if (any_nonzero(bar_raw_coul_corr)) {
        build_occ_3c_pullback_tile(bar_raw_coul_corr, bundle.df_coul_corr().three_center, 0, n_aux,
                                   bar_3c_ao);
      }
      if (!bar_raw_obs_total.empty()) {
        accumulate_obs_3c_pullback_tile(bundle.df_coul_corr().three_center, 0, n_aux, bar_3c_ao);
      }
      if (has_bar_3c_obs_ao) {
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
            const double* src = cot.bar_3c_obs_ao_extra.data() + (mu * n_obs_ao + nu) * n_aux;
            double* dst = bar_3c_ao.data() + (mu * n_ri_ao + nu) * n_aux;
            for (std::size_t a = 0; a < n_aux; ++a) dst[a] += src[a];
          }
        }
      }
      const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
          bundle.ri_system, bundle.df_aux_system, bar_metric_corr, bar_3c_ao);
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        grad[coord] += df_grad[coord];
      }
    } else {
      if (any_nonzero(bar_metric_corr)) {
        const std::vector<double> zero_3c_proxy(proxy_nbf_sq * n_aux, 0.0);
        const auto m_grad = integrals::contract_weighted_density_fitting_derivative(
            proxy_obs, bundle.df_aux_system, bar_metric_corr, zero_3c_proxy);
        for (std::size_t coord = 0; coord < ncoord; ++coord) {
          grad[coord] += m_grad[coord];
        }
      }
      if (any_nonzero(bar_raw_coul_corr) || !bar_raw_obs_total.empty() || has_bar_3c_obs_ao) {
        for (const auto& tile : bundle.corr_aux_tiles) {
          const auto sub_aux = make_aux_tile_system(bundle.df_aux_system, tile);
          const auto df_tile =
              integrals::build_density_fitting_integrals(bundle.ri_system, sub_aux, false, 0.0);
          std::vector<double> bar_3c_ao_tile(n_ri_ao * n_ri_ao * tile.row_count, 0.0);
          if (any_nonzero(bar_raw_coul_corr)) {
            build_occ_3c_pullback_tile(bar_raw_coul_corr, df_tile.three_center, tile.row_begin,
                                       tile.row_count, bar_3c_ao_tile);
          }
          if (!bar_raw_obs_total.empty()) {
            accumulate_obs_3c_pullback_tile(df_tile.three_center, tile.row_begin, tile.row_count,
                                            bar_3c_ao_tile);
          }
          if (has_bar_3c_obs_ao) {
            for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
              for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
                const double* src =
                    cot.bar_3c_obs_ao_extra.data() + (mu * n_obs_ao + nu) * n_aux + tile.row_begin;
                double* dst = bar_3c_ao_tile.data() + (mu * n_ri_ao + nu) * tile.row_count;
                for (std::size_t la = 0; la < tile.row_count; ++la) dst[la] += src[la];
              }
            }
          }
          const std::vector<double> zero_metric_tile(tile.row_count * tile.row_count, 0.0);
          const auto t_grad = integrals::contract_weighted_density_fitting_derivative(
              bundle.ri_system, sub_aux, zero_metric_tile, bar_3c_ao_tile);
          for (std::size_t coord = 0; coord < ncoord; ++coord) {
            grad[coord] += t_grad[coord];
          }
        }
      }
    }
  }

  // 3d. Pull back each F12 geminal operator one at a time (tiling auxiliary rows when active).
  auto pullback_geminal_operator = [&](integrals::GeminalProduct op,
                                       const std::vector<double>& bar_t_occ,
                                       const std::vector<double>& bar_metric) {
    const bool has_3c = any_nonzero(bar_t_occ);
    const bool has_metric = any_nonzero(bar_metric);
    if (!has_3c && !has_metric) {
      return;
    }
    if (!tile_corr) {
      std::vector<double> bar_3c_ao;
      if (has_3c) {
        auto df_val = integrals::build_f12_density_fitting_integrals(
            bundle.ri_system, bundle.df_aux_system, op, bundle.slater, bundle.slater, false);
        build_occ_3c_pullback_tile(bar_t_occ, df_val.three_center, 0, n_aux, bar_3c_ao);
      }
      const std::span<const double> metric_span =
          has_metric ? std::span<const double>(bar_metric) : std::span<const double>{};
      const std::span<const double> three_c_span =
          has_3c ? std::span<const double>(bar_3c_ao) : std::span<const double>{};
      const auto df_grad = integrals::contract_weighted_f12_density_fitting_derivative(
          bundle.ri_system, bundle.df_aux_system, op, bundle.slater, bundle.slater, metric_span,
          three_c_span);
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        grad[coord] += df_grad[coord];
      }
      return;
    }
    if (has_metric) {
      const auto m_grad = integrals::contract_weighted_f12_density_fitting_derivative(
          proxy_obs, bundle.df_aux_system, op, bundle.slater, bundle.slater,
          std::span<const double>(bar_metric), std::span<const double>{});
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        grad[coord] += m_grad[coord];
      }
    }
    if (has_3c) {
      for (const auto& tile : bundle.corr_aux_tiles) {
        const auto sub_aux = make_aux_tile_system(bundle.df_aux_system, tile);
        const auto df_tile = integrals::build_f12_density_fitting_integrals(
            bundle.ri_system, sub_aux, op, bundle.slater, bundle.slater, false);
        std::vector<double> bar_3c_ao_tile;
        build_occ_3c_pullback_tile(bar_t_occ, df_tile.three_center, tile.row_begin, tile.row_count,
                                   bar_3c_ao_tile);
        const auto t_grad = integrals::contract_weighted_f12_density_fitting_derivative(
            bundle.ri_system, sub_aux, op, bundle.slater, bundle.slater, std::span<const double>{},
            std::span<const double>(bar_3c_ao_tile));
        for (std::size_t coord = 0; coord < ncoord; ++coord) {
          grad[coord] += t_grad[coord];
        }
      }
    }
  };
  pullback_geminal_operator(integrals::GeminalProduct::factor, cot.bar_raw_f12, cot.bar_metric_f12);
  pullback_geminal_operator(integrals::GeminalProduct::product, cot.bar_raw_f12_sq,
                            cot.bar_metric_f12_sq);
  pullback_geminal_operator(integrals::GeminalProduct::factor_over_distance, cot.bar_raw_f12_over_r,
                            cot.bar_metric_f12_over_r);
  pullback_geminal_operator(integrals::GeminalProduct::gradient_product, cot.bar_raw_comm,
                            cot.bar_metric_comm);

  if (!cot.bar_c_ri_extra.empty()) {
    if (cot.bar_c_ri_extra.size() != n_ri_ao * n_ri) {
      throw std::invalid_argument("MolecularF12RiCotangents::bar_c_ri_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_ri_ao * n_ri; ++k) {
      bar_c_ri[k] += cot.bar_c_ri_extra[k];
    }
  }
  if (!cot.bar_s_ri_ao_extra.empty()) {
    const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
    if (cot.bar_s_ri_ao_extra.size() != n_ri_ao_sq) {
      throw std::invalid_argument(
          "MolecularF12RiCotangents::bar_s_ri_ao_extra has unexpected size");
    }
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < n_ri_ao_sq; ++k) {
        acc += cot.bar_s_ri_ao_extra[k] * ds[k];
      }
      grad[coord] += acc;
    }
  }

  // Step 4: Exact CABS+ frame pullback: bar_c_ri -> (bar_c_obs, bar_s_ri).
  // When both OBS and CABS are full-rank and the CABS cotangent is subspace-invariant
  // (symmetric C_cabs^T bar_C_cabs), use the condition-gated direct / Ozaki-4 full-rank
  // CABS overlap cotangent (#3531), avoiding explicit eigenvector differentiation.
  std::vector<double> bar_c_obs(n_obs_ao * n_mo_obs, 0.0);
  std::vector<double> bar_c_top(n_obs_ao * n_cabs, 0.0);
  std::vector<double> bar_v(n_cabs_ao * n_cabs, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      bar_c_obs[mu * n_mo_obs + p] = bar_c_ri[mu * n_ri + p];
    }
    for (std::size_t c = 0; c < n_cabs; ++c) {
      bar_c_top[mu * n_cabs + c] = bar_c_ri[mu * n_ri + (n_mo_obs + c)];
    }
  }
  for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
    for (std::size_t c = 0; c < n_cabs; ++c) {
      bar_v[mu * n_cabs + c] = bar_c_ri[(n_obs_ao + mu) * n_ri + (n_mo_obs + c)];
    }
  }

  bool used_direct_full_rank_cabs = (n_cabs == 0);
  if (n_cabs > 0 && n_mo_obs == n_obs_ao && n_cabs == n_cabs_ao) {
    std::vector<double> cabs_frame(n_ri_ao * n_cabs, 0.0);
    std::vector<double> cabs_bar(n_ri_ao * n_cabs, 0.0);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t c = 0; c < n_cabs; ++c) {
        cabs_frame[mu * n_cabs + c] = bundle.c_ri[mu * n_ri + (n_mo_obs + c)];
        cabs_bar[mu * n_cabs + c] = bar_c_ri[mu * n_ri + (n_mo_obs + c)];
      }
    }
    // Verify subspace invariance (symmetry of C_cabs^T bar_C_cabs) before using the
    // basis-invariant full-rank CABS overlap formula.
    std::vector<double> m_check(n_cabs * n_cabs, 0.0);
    tensor::cpu_gemm('T', 'N', n_cabs, n_cabs, n_ri_ao, cabs_frame.data(), cabs_bar.data(),
                     m_check.data(), 1.0, 0.0, plan);
    double max_m = 1.0;
    double max_skew = 0.0;
    for (std::size_t p = 0; p < n_cabs; ++p) {
      for (std::size_t q = 0; q < n_cabs; ++q) {
        (void)core::update_finite_max_abs(max_m, m_check[p * n_cabs + q]);
        (void)core::update_finite_max_abs(max_skew,
                                          m_check[p * n_cabs + q] - m_check[q * n_cabs + p]);
      }
    }
    if (std::isfinite(max_skew) && max_skew <= 1.0e-9 * max_m) {
      bool ozaki_used = false;
      const auto bar_s_full = compute_full_rank_cabs_overlap_cotangent_cpu(
          bundle.ri_one_e.overlap, n_obs_ao, n_ri_ao, cabs_frame, cabs_bar, n_cabs,
          bundle.ozaki_col_norm_threshold, bundle.ozaki_cond_threshold, &ozaki_used, plan);
      if (used_ozaki_out != nullptr && ozaki_used) {
        *used_ozaki_out = true;
      }
      const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
        double acc = 0.0;
        for (std::size_t k = 0; k < n_ri_ao_sq; ++k) {
          acc += bar_s_full[k] * ds[k];
        }
        grad[coord] += acc;
      }
      used_direct_full_rank_cabs = true;
    }
  }

  if (!used_direct_full_rank_cabs) {
    // Pull back C_cabs_top = -C_OBS * (M * V).
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_mo_obs, n_cabs, bar_c_top.data(), bundle.mv.data(),
                     bar_c_obs.data(), -1.0, 1.0, plan);
    std::vector<double> bar_mv(n_mo_obs * n_cabs, 0.0);
    tensor::cpu_gemm('T', 'N', n_mo_obs, n_cabs, n_obs_ao, bundle.rhf.mo_coefficients.data(),
                     bar_c_top.data(), bar_mv.data(), -1.0, 0.0, plan);
    std::vector<double> bar_m(n_mo_obs * n_cabs_ao, 0.0);
    tensor::cpu_gemm('N', 'T', n_mo_obs, n_cabs_ao, n_cabs, bar_mv.data(), bundle.v_cabs.data(),
                     bar_m.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs, n_mo_obs, bundle.m_proj.data(), bar_mv.data(),
                     bar_v.data(), 1.0, 1.0, plan);

    // Pull back V = U_kept * Lambda_kept^{-1/2} via cancellation-free Daleckii-Krein formula
    // (smooth across exact CABS eigenvalue degeneracies such as linear/symmetric p_x, p_y shells).
    std::vector<double> g_cabs(n_cabs_ao * n_cabs, 0.0);
    tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs, n_cabs_ao, bundle.cabs_eig.vectors.data(),
                     bar_v.data(), g_cabs.data(), 1.0, 0.0, plan);
    std::vector<int> kept_slot(n_cabs_ao, -1);
    for (std::size_t col = 0; col < n_cabs; ++col) {
      kept_slot[bundle.kept_cabs[col]] = static_cast<int>(col);
    }
    std::vector<double> bar_s_perp_eig(n_cabs_ao * n_cabs_ao, 0.0);
    for (std::size_t p = 0; p < n_cabs_ao; ++p) {
      const int sp_idx = kept_slot[p];
      const double lp = bundle.cabs_eig.values[p];
      if (sp_idx >= 0) {
        const double sqp = std::sqrt(lp);
        bar_s_perp_eig[p * n_cabs_ao + p] =
            -0.5 * g_cabs[p * n_cabs + static_cast<std::size_t>(sp_idx)] / (lp * sqp);
      }
      for (std::size_t q = p + 1; q < n_cabs_ao; ++q) {
        const int sq_idx = kept_slot[q];
        const double lq = bundle.cabs_eig.values[q];
        double coeff = 0.0;
        if (sp_idx >= 0 && sq_idx >= 0) {
          const double sqp = std::sqrt(lp);
          const double sqq = std::sqrt(lq);
          const double g_pq = g_cabs[p * n_cabs + static_cast<std::size_t>(sq_idx)];
          const double g_qp = g_cabs[q * n_cabs + static_cast<std::size_t>(sp_idx)];
          const double g_sym = 0.5 * (g_pq + g_qp);
          const double g_anti = 0.5 * (g_pq - g_qp);
          coeff = g_sym * (-1.0 / (sqp * sqq * (sqp + sqq)));
          if (std::abs(lq - lp) > 1.0e-12) {
            coeff += g_anti * (1.0 / sqq + 1.0 / sqp) / (lq - lp);
          }
        } else if (sq_idx >= 0) {
          const double sqq = std::sqrt(lq);
          coeff = (g_cabs[p * n_cabs + static_cast<std::size_t>(sq_idx)] / sqq) / (lq - lp);
        } else if (sp_idx >= 0) {
          const double sqp = std::sqrt(lp);
          coeff = (g_cabs[q * n_cabs + static_cast<std::size_t>(sp_idx)] / sqp) / (lp - lq);
        }
        bar_s_perp_eig[p * n_cabs_ao + q] = 0.5 * coeff;
        bar_s_perp_eig[q * n_cabs_ao + p] = 0.5 * coeff;
      }
    }
    std::vector<double> tmp_s(n_cabs_ao * n_cabs_ao, 0.0);
    std::vector<double> bar_s_perp(n_cabs_ao * n_cabs_ao, 0.0);
    tensor::cpu_gemm('N', 'N', n_cabs_ao, n_cabs_ao, n_cabs_ao, bundle.cabs_eig.vectors.data(),
                     bar_s_perp_eig.data(), tmp_s.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_cabs_ao, n_cabs_ao, n_cabs_ao, tmp_s.data(),
                     bundle.cabs_eig.vectors.data(), bar_s_perp.data(), 1.0, 0.0, plan);

    // Pull back S_perp = S_xx - M^T M and M = C_OBS^T S_ox.
    tensor::cpu_gemm('N', 'N', n_mo_obs, n_cabs_ao, n_cabs_ao, bundle.m_proj.data(),
                     bar_s_perp.data(), bar_m.data(), -2.0, 1.0, plan);
    std::vector<double> bar_s_ox(n_obs_ao * n_cabs_ao, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_cabs_ao, n_mo_obs, bundle.rhf.mo_coefficients.data(),
                     bar_m.data(), bar_s_ox.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_mo_obs, n_cabs_ao, bundle.s_ox.data(), bar_m.data(),
                     bar_c_obs.data(), 1.0, 1.0, plan);

    // Contract bar_s_ox and bar_s_xx (= bar_s_perp) against ri_one_e.overlap_derivative.
    const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
          acc += bar_s_ox[mu * n_cabs_ao + nu] * ds[mu * n_ri_ao + (n_obs_ao + nu)];
        }
      }
      for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_cabs_ao; ++nu) {
          acc += bar_s_perp[mu * n_cabs_ao + nu] * ds[(n_obs_ao + mu) * n_ri_ao + (n_obs_ao + nu)];
        }
      }
      grad[coord] += acc;
    }
  }

  if (!cot.bar_c_obs_extra.empty()) {
    if (cot.bar_c_obs_extra.size() != n_obs_ao * n_mo_obs) {
      throw std::invalid_argument("MolecularF12RiCotangents::bar_c_obs_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_obs_ao * n_mo_obs; ++k) {
      bar_c_obs[k] += cot.bar_c_obs_extra[k];
    }
  }

  // Step 5: Exact closed-shell DF-RHF canonical orbital & CPHF Z-vector pullback from bar_c_obs.
  std::vector<double> l_mat(n_mo_obs * n_mo_obs, 0.0);
  tensor::cpu_gemm('T', 'N', n_mo_obs, n_mo_obs, n_obs_ao, bundle.rhf.mo_coefficients.data(),
                   bar_c_obs.data(), l_mat.data(), 1.0, 0.0, plan);

  // Canonical occ-occ and vir-vir rotation density P_mo (handles non-invariant canonical terms
  // automatically while staying zero for subspace-invariant terms).
  std::vector<double> p_mo(n_mo_obs * n_mo_obs, 0.0);
  auto fill_canonical_block = [&](std::size_t begin, std::size_t end) {
    for (std::size_t p = begin; p < end; ++p) {
      for (std::size_t q = p + 1; q < end; ++q) {
        const double anti = l_mat[p * n_mo_obs + q] - l_mat[q * n_mo_obs + p];
        if (std::abs(anti) > 1.0e-13) {
          const double denom = bundle.rhf.orbital_energies[q] - bundle.rhf.orbital_energies[p];
          if (std::abs(denom) <= 1.0e-10) {
            throw std::runtime_error(
                "near-degenerate canonical orbitals with nonzero non-invariant F12 gradient");
          }
          const double val = 0.5 * anti / denom;
          p_mo[p * n_mo_obs + q] = val;
          p_mo[q * n_mo_obs + p] = val;
        }
      }
    }
  };
  fill_canonical_block(0, n_occ);
  fill_canonical_block(n_occ, n_mo_obs);

  // Build CPHF Z-vector RHS Y[a, i] = (L[a, i] - L[i, a]) + 2 * G_RHF(P_mo)[a, i].
  bool use_cuda_cphf = false;
#if GENERATIVEQC_HAS_CUDA
  if (bundle.cuda_ctx != nullptr) {
    use_cuda_cphf = cuda_ops::prepare_rhf_fock_response_cuda(bundle.cuda_ctx.get(), bundle.rhf.b_mo,
                                                             bundle.rhf.naux, bundle.rhf.n_mo);
  }
#endif
  auto eval_rhf_fock_resp = [&](const std::vector<double>& p_in) -> std::vector<double> {
#if GENERATIVEQC_HAS_CUDA
    if (use_cuda_cphf) {
      return cuda_ops::apply_rhf_fock_response_mo_cuda(bundle.cuda_ctx.get(), p_in, bundle.rhf.naux,
                                                       bundle.rhf.n_mo);
    }
#endif
    return apply_rhf_fock_response_mo(bundle.rhf, p_in, plan);
  };
  const auto g_p_rot = eval_rhf_fock_resp(p_mo);
  const std::size_t ov = n_vir * n_occ;
  std::vector<double> rhs_vo(ov, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    const std::size_t pa = n_occ + a;
    for (std::size_t i = 0; i < n_occ; ++i) {
      rhs_vo[a * n_occ + i] =
          (l_mat[pa * n_mo_obs + i] - l_mat[i * n_mo_obs + pa]) + 2.0 * g_p_rot[pa * n_mo_obs + i];
    }
  }

  // Solve RHF orbital Hessian A Z = rhs_vo via preconditioned CG, checking residual convergence
  // on every exit path (including curvature guard and iteration cap) so an unconverged orbital
  // response can never silently feed analytic forces.
  std::vector<double> z_vo(ov, 0.0);
  {
    auto l2_norm = [](const std::vector<double>& v) {
      double acc = 0.0;
      for (double x : v) {
        acc += x * x;
      }
      return std::sqrt(acc);
    };
    const double rhs_norm = l2_norm(rhs_vo);
    // Scale-aware residual tolerance: 1e-12 absolute floor, 1e-12 relative to ||rhs|| for
    // larger systems.
    const double cphf_tol = std::max(1.0e-12, 1.0e-12 * rhs_norm);
    if (!std::isfinite(rhs_norm)) {
      throw std::runtime_error("closed-shell DF-RHF CPHF RHS is non-finite");
    }

    std::vector<double> r = rhs_vo;
    std::vector<double> diag_inv(ov, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        const double gap = bundle.rhf.orbital_energies[n_occ + a] - bundle.rhf.orbital_energies[i];
        if (!std::isfinite(gap) || gap <= 1.0e-10) {
          throw std::runtime_error(
              "closed-shell DF-RHF CPHF encountered non-positive or singular HOMO-LUMO gap");
        }
        diag_inv[a * n_occ + i] = 1.0 / gap;
      }
    }
    std::vector<double> z_pre(ov, 0.0);
    double rz = 0.0;
    for (std::size_t k = 0; k < ov; ++k) {
      z_pre[k] = diag_inv[k] * r[k];
      rz += r[k] * z_pre[k];
    }
    std::vector<double> p_cg = z_pre;
    std::vector<double> sym_p(use_cuda_cphf ? (n_mo_obs * n_mo_obs) : 0, 0.0);
    RhfVoFockResponseWorkspace cpu_vo_ws;
    std::vector<double> g_vo_buf;
    if (!use_cuda_cphf && ov > 0) {
      cpu_vo_ws.init(bundle.rhf);
    }
    std::vector<double> ap(ov, 0.0);
    bool cphf_converged = false;
    const std::size_t max_cg_iters = std::max<std::size_t>(ov * 4, 64);
    for (std::size_t iter = 0; iter < max_cg_iters; ++iter) {
      const double r_norm = l2_norm(r);
      if (std::isfinite(r_norm) && r_norm <= cphf_tol) {
        cphf_converged = true;
        break;
      }
      double pap = 0.0;
      if (use_cuda_cphf) {
        std::fill(sym_p.begin(), sym_p.end(), 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t i = 0; i < n_occ; ++i) {
            sym_p[(n_occ + a) * n_mo_obs + i] = p_cg[a * n_occ + i];
            sym_p[i * n_mo_obs + (n_occ + a)] = p_cg[a * n_occ + i];
          }
        }
        const auto g_sym_p = eval_rhf_fock_resp(sym_p);
        for (std::size_t a = 0; a < n_vir; ++a) {
          const std::size_t pa = n_occ + a;
          for (std::size_t i = 0; i < n_occ; ++i) {
            const double gap = bundle.rhf.orbital_energies[pa] - bundle.rhf.orbital_energies[i];
            const double val = gap * p_cg[a * n_occ + i] + g_sym_p[pa * n_mo_obs + i];
            ap[a * n_occ + i] = val;
            pap += p_cg[a * n_occ + i] * val;
          }
        }
      } else {
        cpu_vo_ws.apply(p_cg, g_vo_buf, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          const std::size_t pa = n_occ + a;
          for (std::size_t i = 0; i < n_occ; ++i) {
            const double gap = bundle.rhf.orbital_energies[pa] - bundle.rhf.orbital_energies[i];
            const double val = gap * p_cg[a * n_occ + i] + g_vo_buf[a * n_occ + i];
            ap[a * n_occ + i] = val;
            pap += p_cg[a * n_occ + i] * val;
          }
        }
      }
      if (!std::isfinite(pap) || pap <= 1.0e-30) {
        break;
      }
      const double alpha = rz / pap;
      double rz_next = 0.0;
      for (std::size_t k = 0; k < ov; ++k) {
        z_vo[k] += alpha * p_cg[k];
        r[k] -= alpha * ap[k];
        z_pre[k] = diag_inv[k] * r[k];
        rz_next += r[k] * z_pre[k];
      }
      const double next_r_norm = l2_norm(r);
      if (std::isfinite(next_r_norm) && next_r_norm <= cphf_tol) {
        cphf_converged = true;
        break;
      }
      if (!std::isfinite(rz) || std::abs(rz) <= 1.0e-300) {
        break;
      }
      const double beta = rz_next / rz;
      for (std::size_t k = 0; k < ov; ++k) {
        p_cg[k] = z_pre[k] + beta * p_cg[k];
      }
      rz = rz_next;
    }
    const double final_r_norm = l2_norm(r);
    if (!cphf_converged && (!std::isfinite(final_r_norm) || final_r_norm > cphf_tol)) {
      throw std::runtime_error(
          "closed-shell DF-RHF CPHF orbital response failed to converge (residual=" +
          std::to_string(final_r_norm) + ", tolerance=" + std::to_string(cphf_tol) + ")");
    }
  }

  // Combine P_tot = P_mo (oo/vv) - 0.5 * Z (vo/ov) in OBS MO basis.
  for (std::size_t a = 0; a < n_vir; ++a) {
    const std::size_t pa = n_occ + a;
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double val = -0.5 * z_vo[a * n_occ + i];
      p_mo[pa * n_mo_obs + i] = val;
      p_mo[i * n_mo_obs + pa] = val;
    }
  }

  // Build exact OBS overlap response matrix bar_s_obs_mo:
  //   -0.5 * sym(L) - 0.5 * (eps_p + eps_q) * P_tot[p, q]
  //   - G_RHF(P_tot)[oo] - 0.5 * G_RHF(P_tot)[vo, ov].
  const auto g_p_tot = eval_rhf_fock_resp(p_mo);
  std::vector<double> bar_s_obs_mo(n_mo_obs * n_mo_obs, 0.0);
  for (std::size_t p = 0; p < n_mo_obs; ++p) {
    for (std::size_t q = 0; q < n_mo_obs; ++q) {
      double val = -0.25 * (l_mat[p * n_mo_obs + q] + l_mat[q * n_mo_obs + p]) -
                   0.5 * (bundle.rhf.orbital_energies[p] + bundle.rhf.orbital_energies[q]) *
                       p_mo[p * n_mo_obs + q];
      if (p < n_occ && q < n_occ) {
        val -= g_p_tot[p * n_mo_obs + q];
      } else if ((p < n_occ && q >= n_occ) || (p >= n_occ && q < n_occ)) {
        val -= 0.5 * g_p_tot[p * n_mo_obs + q];
      }
      bar_s_obs_mo[p * n_mo_obs + q] = val;
    }
  }

  // Transform P_tot and bar_s_obs_mo to OBS AO basis and contract with dS_obs and skeleton dF_obs.
  std::vector<double> tmp_obs(n_obs_ao * n_mo_obs, 0.0);
  std::vector<double> p_ao(n_obs_ao * n_obs_ao, 0.0);
  std::vector<double> bar_s_obs_ao(n_obs_ao * n_obs_ao, 0.0);
  tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, bundle.rhf.mo_coefficients.data(),
                   p_mo.data(), tmp_obs.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_mo_obs, tmp_obs.data(),
                   bundle.rhf.mo_coefficients.data(), p_ao.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, bundle.rhf.mo_coefficients.data(),
                   bar_s_obs_mo.data(), tmp_obs.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_mo_obs, tmp_obs.data(),
                   bundle.rhf.mo_coefficients.data(), bar_s_obs_ao.data(), 1.0, 0.0, plan);

  const std::size_t n_obs_ao_sq = n_obs_ao * n_obs_ao;
  if (!cot.bar_s_obs_ao_extra.empty()) {
    if (cot.bar_s_obs_ao_extra.size() != n_obs_ao_sq) {
      throw std::invalid_argument(
          "MolecularF12RiCotangents::bar_s_obs_ao_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_obs_ao_sq; ++k) {
      bar_s_obs_ao[k] += cot.bar_s_obs_ao_extra[k];
    }
  }
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    const double* ds = bundle.rhf.one_e.overlap_derivative.data() + coord * n_obs_ao_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < n_obs_ao_sq; ++k) {
      acc += bar_s_obs_ao[k] * ds[k];
    }
    grad[coord] += acc;
  }
  accumulate_rhf_skeleton_fock_gradient(bundle.rhf, bundle.obs_system, bundle.jk_aux_system, p_ao,
                                        plan, grad);

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    forces[coord] = -grad[coord];
  }
  return forces;
}

}  // namespace

bool cabs_overlap_cotangent_needs_ozaki_cpu(std::span<const double> overlap_ri,
                                            std::size_t n_obs_ao, std::size_t n_ri_ao,
                                            std::span<const double> cabs_frame, std::size_t n_cabs,
                                            double col_norm_threshold, double cond_threshold,
                                            const tensor::CpuLinalgPlan& plan) {
  if (n_cabs == 0 || n_obs_ao == 0 || n_ri_ao < n_obs_ao ||
      overlap_ri.size() != n_ri_ao * n_ri_ao || cabs_frame.size() != n_ri_ao * n_cabs) {
    throw std::invalid_argument("invalid dimensions for CABS overlap Ozaki gate");
  }
  double max_col_norm = 0.0;
  for (std::size_t c = 0; c < n_cabs; ++c) {
    double sum_sq = 0.0;
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      const double v = cabs_frame[mu * n_cabs + c];
      sum_sq += v * v;
    }
    const double nrm = std::sqrt(sum_sq);
    if (!std::isfinite(nrm) || nrm > col_norm_threshold) {
      return true;
    }
    max_col_norm = std::max(max_col_norm, nrm);
  }
  std::vector<double> s_oo(n_obs_ao * n_obs_ao, 0.0);
  for (std::size_t i = 0; i < n_obs_ao; ++i) {
    for (std::size_t j = 0; j < n_obs_ao; ++j) {
      s_oo[i * n_obs_ao + j] = 0.5 * (overlap_ri[i * n_ri_ao + j] + overlap_ri[j * n_ri_ao + i]);
    }
  }
  const auto eig = symmetric_eigen_precise(std::move(s_oo), n_obs_ao, plan);
  if (eig.values.empty()) return true;
  const double l_min = eig.values.front();
  const double l_max = eig.values.back();
  if (!std::isfinite(l_min) || !std::isfinite(l_max) || l_min <= 0.0 ||
      (l_max / l_min) > cond_threshold) {
    return true;
  }
  (void)max_col_norm;
  return false;
}

std::vector<double> compute_full_rank_cabs_overlap_cotangent_cpu(
    std::span<const double> overlap_ri, std::size_t n_obs_ao, std::size_t n_ri_ao,
    std::span<const double> cabs_frame, std::span<const double> cabs_frame_bar, std::size_t n_cabs,
    double col_norm_threshold, double cond_threshold, bool* used_ozaki_out,
    const tensor::CpuLinalgPlan& plan) {
  if (n_ri_ao <= n_obs_ao || n_cabs != n_ri_ao - n_obs_ao ||
      overlap_ri.size() != n_ri_ao * n_ri_ao || cabs_frame.size() != n_ri_ao * n_cabs ||
      cabs_frame_bar.size() != n_ri_ao * n_cabs) {
    throw std::invalid_argument(
        "full-rank CABS overlap cotangent requires n_cabs == n_ri_ao - n_obs_ao");
  }
  const bool need_ozaki = cabs_overlap_cotangent_needs_ozaki_cpu(
      overlap_ri, n_obs_ao, n_ri_ao, cabs_frame, n_cabs, col_norm_threshold, cond_threshold, plan);
  if (need_ozaki) {
    if (used_ozaki_out != nullptr) *used_ozaki_out = true;
    return compute_full_rank_cabs_overlap_cotangent_compensated(overlap_ri, n_obs_ao, n_ri_ao,
                                                                cabs_frame, cabs_frame_bar, n_cabs);
  }
  // Well-conditioned full-rank fast path: direct FP64 BLAS.
  std::vector<double> s_oo(n_obs_ao * n_obs_ao, 0.0);
  for (std::size_t i = 0; i < n_obs_ao; ++i) {
    for (std::size_t j = 0; j < n_obs_ao; ++j) {
      s_oo[i * n_obs_ao + j] = 0.5 * (overlap_ri[i * n_ri_ao + j] + overlap_ri[j * n_ri_ao + i]);
    }
  }
  std::vector<double> chol_l;
  if (!cholesky_lower_fp64(s_oo, n_obs_ao, chol_l)) {
    if (used_ozaki_out != nullptr) *used_ozaki_out = true;
    return compute_full_rank_cabs_overlap_cotangent_compensated(overlap_ri, n_obs_ao, n_ri_ao,
                                                                cabs_frame, cabs_frame_bar, n_cabs);
  }
  std::vector<double> m_mat(n_cabs * n_cabs, 0.0);
  tensor::cpu_gemm('T', 'N', n_cabs, n_cabs, n_ri_ao, cabs_frame.data(), cabs_frame_bar.data(),
                   m_mat.data(), 1.0, 0.0, plan);
  for (std::size_t p = 0; p < n_cabs; ++p) {
    for (std::size_t q = p + 1; q < n_cabs; ++q) {
      const double sym = 0.5 * (m_mat[p * n_cabs + q] + m_mat[q * n_cabs + p]);
      m_mat[p * n_cabs + q] = sym;
      m_mat[q * n_cabs + p] = sym;
    }
  }
  std::vector<double> o_g_obs;
  cholesky_solve_fp64(chol_l, n_obs_ao, n_cabs, cabs_frame_bar.data(), o_g_obs);
  std::vector<double> cr(n_ri_ao * n_ri_ao, 0.0);
  tensor::cpu_gemm('N', 'T', n_obs_ao, n_ri_ao, n_cabs, o_g_obs.data(), cabs_frame.data(),
                   cr.data(), 1.0, 0.0, plan);
  std::vector<double> cm(n_ri_ao * n_cabs, 0.0);
  std::vector<double> norm_term(n_ri_ao * n_ri_ao, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_cabs, cabs_frame.data(), m_mat.data(), cm.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_cabs, cm.data(), cabs_frame.data(),
                   norm_term.data(), 1.0, 0.0, plan);
  std::vector<double> bar_s(n_ri_ao * n_ri_ao, 0.0);
  bool all_finite = true;
  for (std::size_t i = 0; i < n_ri_ao; ++i) {
    for (std::size_t j = i; j < n_ri_ao; ++j) {
      const double v =
          -0.5 * (cr[i * n_ri_ao + j] + cr[j * n_ri_ao + i]) - 0.5 * norm_term[i * n_ri_ao + j];
      if (!std::isfinite(v)) {
        all_finite = false;
      }
      bar_s[i * n_ri_ao + j] = v;
      bar_s[j * n_ri_ao + i] = v;
    }
  }
  if (!all_finite) {
    if (used_ozaki_out != nullptr) *used_ozaki_out = true;
    return compute_full_rank_cabs_overlap_cotangent_compensated(overlap_ri, n_obs_ao, n_ri_ao,
                                                                cabs_frame, cabs_frame_bar, n_cabs);
  }
  if (used_ozaki_out != nullptr) *used_ozaki_out = false;
  return bar_s;
}

MolecularF12ForceSession::MolecularF12ForceSession(
    std::shared_ptr<detail::FullMolecularF12Bundle> impl)
    : impl_(std::move(impl)) {}

MolecularF12ForceSession MolecularF12ForceSession::prepare(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, bool with_derivatives,
    const MolecularDfMp2F12Options& options, bool build_obs_corr_df,
    bool retain_local_f12_domain_data, bool retain_obs_three_center_corr) {
  auto bundle = std::make_shared<detail::FullMolecularF12Bundle>(build_full_molecular_f12_bundle(
      obs_system, cabs_system, df_aux_system, with_derivatives, options, build_obs_corr_df,
      retain_local_f12_domain_data, retain_obs_three_center_corr));
  return MolecularF12ForceSession(std::move(bundle));
}

const PreparedMolecularF12State& MolecularF12ForceSession::state() const { return impl_->state; }
std::size_t MolecularF12ForceSession::ncoord() const noexcept { return impl_->ncoord; }
std::size_t MolecularF12ForceSession::n_ri_ao() const noexcept { return impl_->n_ri_ao; }
std::size_t MolecularF12ForceSession::n_cabs_ao() const noexcept { return impl_->n_cabs_ao; }
const std::vector<double>& MolecularF12ForceSession::c_ri() const { return impl_->c_ri; }
const std::vector<double>& MolecularF12ForceSession::s_ri() const {
  return impl_->ri_one_e.overlap;
}
const std::vector<double>& MolecularF12ForceSession::corr_coulomb_metric() const {
  return impl_->df_coul_corr().metric;
}
const std::vector<double>& MolecularF12ForceSession::corr_coulomb_metric_whitener() const {
  return impl_->coul_metric_corr().inverse_square_root;
}
std::size_t MolecularF12ForceSession::corr_coulomb_metric_rank() const noexcept {
  return impl_->coul_metric_corr().effective_rank;
}
const std::vector<double>& MolecularF12ForceSession::raw_coul_obs() const {
  return impl_->raw_coul_obs;
}
const std::vector<double>& MolecularF12ForceSession::obs_three_center_corr() const {
  return impl_->obs_three_center_corr;
}
const std::vector<double>& MolecularF12ForceSession::b_mo_corr() const { return impl_->b_mo_corr; }
const std::vector<double>& MolecularF12ForceSession::fit_coul_obs() const {
  return impl_->fit_coul_obs;
}
std::vector<double> MolecularF12ForceSession::hf_forces() const {
  if (!impl_->has_derivatives) {
    throw std::logic_error(
        "MolecularF12ForceSession::hf_forces requires prepare(..., with_derivatives=true)");
  }
  return compute_df_rhf_forces(impl_->rhf, impl_->obs_system, impl_->jk_aux_system,
                               impl_->linalg_plan);
}
std::vector<double> MolecularF12ForceSession::pullback_forces(const MolecularF12RiCotangents& cot,
                                                              std::size_t& work_acc,
                                                              bool* used_ozaki_out) const {
  if (!impl_->has_derivatives) {
    throw std::logic_error(
        "MolecularF12ForceSession::pullback_forces requires prepare(..., with_derivatives=true)");
  }
  return pullback_ri_cotangents_to_forces(*impl_, cot, impl_->linalg_plan, work_acc,
                                          used_ozaki_out);
}
#if GENERATIVEQC_HAS_CUDA
cuda_ops::MolF12CudaContext* MolecularF12ForceSession::cuda_context() const noexcept {
  return impl_ != nullptr ? impl_->cuda_ctx.get() : nullptr;
}
#endif

void validate_and_symmetrize_extended_df_fock_cpu(std::span<double> fock_ri, std::size_t n_ri,
                                                  std::size_t n_occ,
                                                  std::span<const double> obs_orbital_energies,
                                                  double jk_metric_condition_number) {
  if (n_ri == 0 || n_ri > std::numeric_limits<std::size_t>::max() / n_ri ||
      fock_ri.size() != n_ri * n_ri || obs_orbital_energies.size() > n_ri ||
      n_occ > obs_orbital_energies.size()) {
    throw std::invalid_argument("extended DF Fock validation received inconsistent dimensions");
  }
  double scale = 1.0;
  for (double eps : obs_orbital_energies) {
    if (!std::isfinite(eps)) {
      throw std::invalid_argument("OBS orbital energies must be finite for extended Fock check");
    }
    scale = std::max(scale, std::abs(eps));
  }
  // Scale-aware tolerance accommodates large diffuse orbital-energy spans while keeping
  // occupied-row consistency anchored to a tight 2e-8 Eh bound (#3528). Symmetry skew
  // also accounts for FP64 rounding in K_ri = raw^T (J_jk^{-1} raw) proportional to
  // cond(J_jk) (e.g., cond(J_jk) ~ 1e9 on heavy-element def2-universal-JKFIT sets).
  const double fock_tol = 2.0e-8 + 2.0e-10 * scale;
  double fock_scale = scale;
  for (double v : fock_ri) {
    if (!std::isfinite(v)) {
      throw std::runtime_error("physical extended DF Fock contains non-finite entries");
    }
    fock_scale = std::max(fock_scale, std::abs(v));
  }
  const double cond_term =
      (std::isfinite(jk_metric_condition_number) && jk_metric_condition_number > 1.0)
          ? std::min(1.0e-4, 1.0e-14 * jk_metric_condition_number)
          : 0.0;
  const double skew_tol = 2.0e-8 + 2.0e-10 * fock_scale + cond_term;
  double max_skew = 0.0;
  for (std::size_t p = 0; p < n_ri; ++p) {
    for (std::size_t q = p + 1; q < n_ri; ++q) {
      const double a = fock_ri[p * n_ri + q];
      const double b = fock_ri[q * n_ri + p];
      (void)core::update_finite_max_abs(max_skew, a - b);
    }
  }
  if (!std::isfinite(max_skew) || max_skew > skew_tol) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "physical extended DF Fock is asymmetric: max skew %.4e Eh (tol=%.4e)", max_skew,
                  skew_tol);
    throw std::runtime_error(buf);
  }
  for (std::size_t p = 0; p < n_ri; ++p) {
    for (std::size_t q = p + 1; q < n_ri; ++q) {
      const double sym = std::midpoint(fock_ri[p * n_ri + q], fock_ri[q * n_ri + p]);
      fock_ri[p * n_ri + q] = sym;
      fock_ri[q * n_ri + p] = sym;
    }
  }
  const std::size_t n_mo = obs_orbital_energies.size();
  double max_obs_err = 0.0;
  double max_occ_err = 0.0;
  for (std::size_t p = 0; p < n_mo; ++p) {
    for (std::size_t q = 0; q < n_mo; ++q) {
      const double expected = (p == q) ? obs_orbital_energies[p] : 0.0;
      const double err = std::abs(fock_ri[p * n_ri + q] - expected);
      max_obs_err = std::max(max_obs_err, err);
      if (p < n_occ || q < n_occ) {
        max_occ_err = std::max(max_occ_err, err);
      }
    }
  }
  if (!std::isfinite(max_obs_err) || max_occ_err > 2.0e-8 || max_obs_err > fock_tol) {
    throw std::runtime_error("extended DF Fock does not reproduce canonical SCF reference: occ=" +
                             std::to_string(max_occ_err) + " all=" + std::to_string(max_obs_err));
  }
}

PreparedMolecularF12State prepare_molecular_df_mp2_f12(const core::System& obs_system,
                                                       const core::System& cabs_system,
                                                       const core::System& df_aux_system,
                                                       const MolecularDfMp2F12Options& options) {
  return build_full_molecular_f12_bundle(obs_system, cabs_system, df_aux_system, false, options)
      .state;
}

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cpu(const core::System& obs_system,
                                                         const core::System& cabs_system,
                                                         const core::System& df_aux_system,
                                                         const MolecularDfMp2F12Options& options) {
  if (options.unrestricted || obs_system.multiplicity != 1) {
    if (!options.active_occupied_rotation.empty() || !options.reference_active_occ_mo.empty() ||
        static_cast<bool>(options.f12_orbital_weight_callback)) {
      throw std::invalid_argument(
          "compute_molecular_df_mp2_f12_cpu open-shell UHF does not support "
          "active_occupied_rotation, reference_active_occ_mo, or f12_orbital_weight_callback");
    }
    return detail::compute_molecular_df_mp2_f12_uhf_cpu(obs_system, cabs_system, df_aux_system,
                                                        options);
  }
  const auto bundle = build_full_molecular_f12_bundle(obs_system, cabs_system, df_aux_system,
                                                      options.compute_forces, options);
  const auto& state = bundle.state;
  const std::size_t n_occ = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_aux_jk = state.n_aux_jk;

  const bool use_compensated = state.used_inverse_cholesky_whitening;
  ScopedMolLinalgPlan scoped_plan(options.linalg_plan, use_compensated);

  // 1. Extended DF Fock and exchange in RI space via build-time AOT kernel.
  namespace cabs_aot = generativeqc::f12::cabs_generated;
  std::vector<double> fock_arena(cabs_aot::extended_df_fock_arena_elements(n_occ, n_ext, n_aux_jk),
                                 0.0);
  cabs_aot::extended_df_fock_Inputs fock_in{};
  fock_in.fit = state.fit_occ.data();
  fock_in.hcore = state.hcore_ri.data();
  fock_in.raw_coulomb_all = state.raw_coulomb_all.data();
  const auto fock_out = cabs_aot::run_extended_df_fock_cpu(
      n_occ, n_ext, n_aux_jk, fock_in, fock_arena.data(), fock_arena.size(), &dispatch_mol_gemm);
  std::vector<double> fock_ri(fock_out.fock, fock_out.fock + n_ri * n_ri);
  validate_and_symmetrize_extended_df_fock_cpu(fock_ri, n_ri, n_occ, state.orbital_energies_obs,
                                               state.jk_metric_condition_number);
  const std::vector<double> exchange_ri(fock_out.exchange, fock_out.exchange + n_ri * n_ri);

  std::size_t total_work = cabs_aot::extended_df_fock_contraction_work(n_occ, n_ext, n_aux_jk);

  // 2. Solve CABS singles correction and optional Fock VJP (#3199).
  const auto cabs =
      solve_cabs_singles_cpu(n_occ, n_ri, fock_ri, options.compute_forces, options.linalg_plan);
  total_work += cabs.contraction_work;
  double cabs_max_res = 0.0;
  (void)core::finite_max_abs(cabs.residual, cabs_max_res);

  // 3. Evaluate all i <= j MP2-F12/3C(FIX) and ordinary DF-MP2 pair energies + optional VJPs
  // (#3200).
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  const std::size_t diag_arena = pair_aot::mp2_f12_diag_arena_elements(n_occ, n_vir, n_cabs, n_aux);
  const std::size_t offdiag_arena =
      (n_occ > 1) ? pair_aot::mp2_f12_offdiag_arena_elements(n_occ, n_vir, n_cabs, n_aux) : 0;
  std::size_t max_pair_arena = std::max(diag_arena, offdiag_arena);
  if (options.compute_forces) {
    max_pair_arena = std::max(
        max_pair_arena, pair_aot::mp2_f12_diag_vjp_arena_elements(n_occ, n_vir, n_cabs, n_aux));
    if (n_occ > 1) {
      max_pair_arena = std::max(max_pair_arena, pair_aot::mp2_f12_offdiag_vjp_arena_elements(
                                                    n_occ, n_vir, n_cabs, n_aux));
    }
  }
  std::vector<double> pair_arena(max_pair_arena, 0.0);

  std::optional<RiCotangentBundle> mp2_cot_opt;
  std::optional<RiCotangentBundle> f12_cot_opt;
  if (options.compute_forces) {
    mp2_cot_opt.emplace(n_occ, n_ri, n_aux);
    f12_cot_opt.emplace(n_occ, n_ri, n_aux);
  }

  auto add_occ_slice = [&](std::vector<double>& dst_all, std::size_t occ_idx, const double* src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* dst = dst_all.data() + (a * n_occ + occ_idx) * n_ri;
      const double* s = src + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) {
        dst[p] += s[p];
      }
    }
  };
  auto add_vec = [](std::vector<double>& dst, const double* src) {
    for (std::size_t k = 0; k < dst.size(); ++k) {
      dst[k] += src[k];
    }
  };

  double mp2_energy = 0.0;
  double f12_energy = 0.0;
  const auto occ_space = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs, state.orbital_energies_obs, n_occ,
      options.n_frozen_core, options.frozen_occupied_indices, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_cpu", false, "rhf");
  const auto& active_occ = occ_space.active_indices;
  validate_frozen_core_orbital_gap(n_occ, active_occ, state.orbital_energies_obs, 1,
                                   "compute_molecular_df_mp2_f12_cpu");
  const std::size_t n_act = active_occ.size();
  const std::size_t n_frz = occ_space.frozen_indices.size();
  if ((!options.frozen_occupied_indices.empty() ||
       (options.frozen_core_policy.has_value() && options.use_shell_character_frozen_core)) &&
      (!options.active_occupied_rotation.empty() || !options.reference_active_occ_mo.empty() ||
       static_cast<bool>(options.f12_orbital_weight_callback))) {
    throw std::invalid_argument(
        "compute_molecular_df_mp2_f12_cpu explicit/shell-character frozen_occupied_indices cannot "
        "be combined with active_occupied_rotation, reference_active_occ_mo, or "
        "f12_orbital_weight_callback");
  }
  std::vector<double> orbital_f12_energies(n_act, 0.0);
  std::vector<double> select_i(n_occ, 0.0);
  std::vector<double> select_j(n_occ, 0.0);
  const double bar_one = 1.0;

  // Pre-pack contiguous [n_aux, n_vir] virtual slices of fit_by_occ and
  // raw_coulomb_by_occ for active occupied orbitals so ordinary DF-MP2 force
  // pullbacks use BLAS3 GEMM (or compensated GEMM under inverse-Cholesky RI
  // metrics) instead of O(n_occ^2 * n_aux * n_vir^2) scalar triple loops.
  std::vector<std::vector<double>> fit_vir_by_act;
  std::vector<std::vector<double>> raw_vir_by_act;
  std::vector<std::vector<double>> bar_fit_vir_by_act;
  std::vector<std::vector<double>> bar_raw_vir_by_act;
  if (options.compute_forces && n_vir > 0 && n_aux > 0) {
    fit_vir_by_act.resize(n_act);
    raw_vir_by_act.resize(n_act);
    bar_fit_vir_by_act.resize(n_act);
    bar_raw_vir_by_act.resize(n_act);
    for (std::size_t ia = 0; ia < n_act; ++ia) {
      const std::size_t i = active_occ[ia];
      fit_vir_by_act[ia].resize(n_aux * n_vir);
      raw_vir_by_act[ia].resize(n_aux * n_vir);
      bar_fit_vir_by_act[ia].assign(n_aux * n_vir, 0.0);
      bar_raw_vir_by_act[ia].assign(n_aux * n_vir, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        std::copy_n(state.fit_by_occ[i].data() + p * n_ri + n_occ, n_vir,
                    fit_vir_by_act[ia].data() + p * n_vir);
        std::copy_n(state.raw_coulomb_by_occ[i].data() + p * n_ri + n_occ, n_vir,
                    raw_vir_by_act[ia].data() + p * n_vir);
      }
    }
  }

  for (std::size_t ia = 0; ia < n_act; ++ia) {
    const std::size_t i = active_occ[ia];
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
    orbital_f12_energies[ia] += dout.pair_energy[0];
    total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

    // Ordinary closed-shell DF-MP2 diagonal pair energy & exact cotangents.
    std::vector<double> bar_g_diag;
    if (options.compute_forces) {
      bar_g_diag.assign(n_vir * n_vir, 0.0);
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        const std::size_t ab = a * n_vir + b;
        const double gab = dout.g[ab];
        const double inv_g = dout.inverse_gap[ab];
        mp2_energy -= gab * gab * inv_g;
        if (options.compute_forces) {
          auto& mp2_cot = *mp2_cot_opt;
          bar_g_diag[ab] = -2.0 * gab * inv_g;
          const double bar_gap = gab * gab * inv_g * inv_g;
          mp2_cot.bar_fock[(n_occ + a) * n_ri + (n_occ + a)] += bar_gap;
          mp2_cot.bar_fock[(n_occ + b) * n_ri + (n_occ + b)] += bar_gap;
          mp2_cot.bar_fock[i * n_ri + i] -= 2.0 * bar_gap;
        }
      }
    }
    if (options.compute_forces) {
      auto& f12_cot = *f12_cot_opt;
      if (n_vir > 0 && n_aux > 0) {
        dispatch_mol_gemm(false, true, n_aux, n_vir, n_vir, 1.0, raw_vir_by_act[ia].data(), n_vir,
                          bar_g_diag.data(), n_vir, 1.0, bar_fit_vir_by_act[ia].data(), n_vir);
        dispatch_mol_gemm(false, false, n_aux, n_vir, n_vir, 1.0, fit_vir_by_act[ia].data(), n_vir,
                          bar_g_diag.data(), n_vir, 1.0, bar_raw_vir_by_act[ia].data(), n_vir);
      }

      // Compiler-generated MP2-F12/3C(FIX) diagonal pair VJP!
      pair_aot::mp2_f12_diag_vjp_Inputs dv{};
      dv.bar_pair_energy = &bar_one;
      dv.exchange = exchange_ri.data();
      dv.fit_i = state.fit_by_occ[i].data();
      dv.fock = fock_ri.data();
      dv.metric_double_commutator = state.metric_double_commutator.data();
      dv.metric_f12 = state.metric_f12.data();
      dv.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
      dv.metric_f12_squared = state.metric_f12_squared.data();
      dv.raw_coulomb_i = state.raw_coulomb_by_occ[i].data();
      dv.raw_double_commutator_i = state.raw_double_commutator_by_occ[i].data();
      dv.raw_f12_i = state.raw_f12_by_occ[i].data();
      dv.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i].data();
      dv.raw_f12_squared_i = state.raw_f12_squared_by_occ[i].data();
      dv.select_i = select_i.data();
      const auto dv_out =
          pair_aot::run_mp2_f12_diag_vjp_cpu(n_occ, n_vir, n_cabs, n_aux, dv, pair_arena.data(),
                                             pair_arena.size(), &dispatch_mol_gemm);
      total_work += pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ, n_vir, n_cabs, n_aux);

      add_vec(f12_cot.bar_fock, dv_out.bar_fock);
      add_vec(f12_cot.bar_exchange, dv_out.bar_exchange);
      add_occ_slice(f12_cot.bar_fit_corr, i, dv_out.bar_fit_i);
      add_occ_slice(f12_cot.bar_raw_coul_corr, i, dv_out.bar_raw_coulomb_i);
      add_occ_slice(f12_cot.bar_raw_f12, i, dv_out.bar_raw_f12_i);
      add_occ_slice(f12_cot.bar_raw_f12_sq, i, dv_out.bar_raw_f12_squared_i);
      add_occ_slice(f12_cot.bar_raw_f12_over_r, i, dv_out.bar_raw_f12_over_coulomb_i);
      add_occ_slice(f12_cot.bar_raw_comm, i, dv_out.bar_raw_double_commutator_i);
      add_vec(f12_cot.bar_metric_f12, dv_out.bar_metric_f12);
      add_vec(f12_cot.bar_metric_f12_sq, dv_out.bar_metric_f12_squared);
      add_vec(f12_cot.bar_metric_f12_over_r, dv_out.bar_metric_f12_over_coulomb);
      add_vec(f12_cot.bar_metric_comm, dv_out.bar_metric_double_commutator);
    }

    for (std::size_t ja = ia + 1; ja < n_act; ++ja) {
      const std::size_t j = active_occ[ja];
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
      orbital_f12_energies[ia] += 0.5 * oout.pair_energy[0];
      orbital_f12_energies[ja] += 0.5 * oout.pair_energy[0];
      total_work += pair_aot::mp2_f12_offdiag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

      // Ordinary closed-shell DF-MP2 off-diagonal pair & exact cotangents.
      std::vector<double> bar_g_off;
      if (options.compute_forces) {
        bar_g_off.assign(n_vir * n_vir, 0.0);
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double gab = oout.g[a * n_vir + b];
          const double gba = oout.g[b * n_vir + a];
          const double inv_g = oout.inverse_gap[a * n_vir + b];
          mp2_energy -= 2.0 * (2.0 * gab - gba) * gab * inv_g;
          if (options.compute_forces) {
            auto& mp2_cot = *mp2_cot_opt;
            bar_g_off[a * n_vir + b] = -2.0 * (4.0 * gab - 2.0 * gba) * inv_g;
            const double bar_gap = 2.0 * (2.0 * gab - gba) * gab * inv_g * inv_g;
            mp2_cot.bar_fock[(n_occ + a) * n_ri + (n_occ + a)] += bar_gap;
            mp2_cot.bar_fock[(n_occ + b) * n_ri + (n_occ + b)] += bar_gap;
            mp2_cot.bar_fock[i * n_ri + i] -= bar_gap;
            mp2_cot.bar_fock[j * n_ri + j] -= bar_gap;
          }
        }
      }
      if (options.compute_forces) {
        auto& f12_cot = *f12_cot_opt;
        if (n_vir > 0 && n_aux > 0) {
          dispatch_mol_gemm(false, true, n_aux, n_vir, n_vir, 1.0, raw_vir_by_act[ja].data(), n_vir,
                            bar_g_off.data(), n_vir, 1.0, bar_fit_vir_by_act[ia].data(), n_vir);
          dispatch_mol_gemm(false, false, n_aux, n_vir, n_vir, 1.0, fit_vir_by_act[ia].data(),
                            n_vir, bar_g_off.data(), n_vir, 1.0, bar_raw_vir_by_act[ja].data(),
                            n_vir);
        }

        // Compiler-generated MP2-F12/3C(FIX) off-diagonal pair VJP!
        pair_aot::mp2_f12_offdiag_vjp_Inputs ov{};
        ov.bar_pair_energy = &bar_one;
        ov.exchange = exchange_ri.data();
        ov.fit_i = state.fit_by_occ[i].data();
        ov.fit_j = state.fit_by_occ[j].data();
        ov.fock = fock_ri.data();
        ov.metric_double_commutator = state.metric_double_commutator.data();
        ov.metric_f12 = state.metric_f12.data();
        ov.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
        ov.metric_f12_squared = state.metric_f12_squared.data();
        ov.raw_coulomb_j = state.raw_coulomb_by_occ[j].data();
        ov.raw_double_commutator_i = state.raw_double_commutator_by_occ[i].data();
        ov.raw_double_commutator_j = state.raw_double_commutator_by_occ[j].data();
        ov.raw_f12_i = state.raw_f12_by_occ[i].data();
        ov.raw_f12_j = state.raw_f12_by_occ[j].data();
        ov.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i].data();
        ov.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j].data();
        ov.raw_f12_squared_i = state.raw_f12_squared_by_occ[i].data();
        ov.raw_f12_squared_j = state.raw_f12_squared_by_occ[j].data();
        ov.select_i = select_i.data();
        ov.select_j = select_j.data();
        const auto ov_out = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
            n_occ, n_vir, n_cabs, n_aux, ov, pair_arena.data(), pair_arena.size(),
            &dispatch_mol_gemm);
        total_work += pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ, n_vir, n_cabs, n_aux);

        add_vec(f12_cot.bar_fock, ov_out.bar_fock);
        add_vec(f12_cot.bar_exchange, ov_out.bar_exchange);
        add_occ_slice(f12_cot.bar_fit_corr, i, ov_out.bar_fit_i);
        add_occ_slice(f12_cot.bar_fit_corr, j, ov_out.bar_fit_j);
        add_occ_slice(f12_cot.bar_raw_coul_corr, j, ov_out.bar_raw_coulomb_j);
        add_occ_slice(f12_cot.bar_raw_f12, i, ov_out.bar_raw_f12_i);
        add_occ_slice(f12_cot.bar_raw_f12, j, ov_out.bar_raw_f12_j);
        add_occ_slice(f12_cot.bar_raw_f12_sq, i, ov_out.bar_raw_f12_squared_i);
        add_occ_slice(f12_cot.bar_raw_f12_sq, j, ov_out.bar_raw_f12_squared_j);
        add_occ_slice(f12_cot.bar_raw_f12_over_r, i, ov_out.bar_raw_f12_over_coulomb_i);
        add_occ_slice(f12_cot.bar_raw_f12_over_r, j, ov_out.bar_raw_f12_over_coulomb_j);
        add_occ_slice(f12_cot.bar_raw_comm, i, ov_out.bar_raw_double_commutator_i);
        add_occ_slice(f12_cot.bar_raw_comm, j, ov_out.bar_raw_double_commutator_j);
        add_vec(f12_cot.bar_metric_f12, ov_out.bar_metric_f12);
        add_vec(f12_cot.bar_metric_f12_sq, ov_out.bar_metric_f12_squared);
        add_vec(f12_cot.bar_metric_f12_over_r, ov_out.bar_metric_f12_over_coulomb);
        add_vec(f12_cot.bar_metric_comm, ov_out.bar_metric_double_commutator);
      }
    }
  }

  if (options.compute_forces && n_vir > 0 && n_aux > 0) {
    auto& mp2_cot = *mp2_cot_opt;
    for (std::size_t ia = 0; ia < n_act; ++ia) {
      const std::size_t i = active_occ[ia];
      for (std::size_t p = 0; p < n_aux; ++p) {
        const double* bfit_src = bar_fit_vir_by_act[ia].data() + p * n_vir;
        const double* braw_src = bar_raw_vir_by_act[ia].data() + p * n_vir;
        double* bfit_dst = mp2_cot.bar_fit_corr.data() + (p * n_occ + i) * n_ri + n_occ;
        double* braw_dst = mp2_cot.bar_raw_coul_corr.data() + (p * n_occ + i) * n_ri + n_occ;
        for (std::size_t a = 0; a < n_vir; ++a) {
          bfit_dst[a] += bfit_src[a];
          braw_dst[a] += braw_src[a];
        }
      }
    }
  }

  // Optional same-root subspace check and per-localized-orbital F12/3C(FIX) evaluation
  // (plus exact weighted force & localization-rotation pullback for Kállay (T+)).
  double same_root_err = 0.0;
  std::vector<double> o_align(n_act * n_act, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) o_align[i * n_act + i] = 1.0;
  if (!options.reference_active_occ_mo.empty()) {
    const std::size_t n_obs = state.n_obs_ao;
    const std::size_t n_mo_obs = n_occ + n_vir;
    if (options.reference_active_occ_mo.size() != n_obs * n_act) {
      throw std::invalid_argument("MolecularDfMp2F12Options reference_active_occ_mo size mismatch");
    }
    std::vector<double> c_f12_act(n_obs * n_act, 0.0);
    for (std::size_t mu = 0; mu < n_obs; ++mu) {
      for (std::size_t i = 0; i < n_act; ++i) {
        c_f12_act[mu * n_act + i] = state.mo_coefficients_obs[mu * n_mo_obs + (n_frz + i)];
      }
    }
    std::vector<double> s_cref(n_obs * n_act, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs, n_act, n_obs, state.obs_overlap.data(),
                     options.reference_active_occ_mo.data(), s_cref.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_act, n_act, n_obs, c_f12_act.data(), s_cref.data(), o_align.data(),
                     1.0, 0.0, options.linalg_plan);
    std::vector<double> oto(n_act * n_act, 0.0);
    tensor::cpu_gemm('T', 'N', n_act, n_act, n_act, o_align.data(), o_align.data(), oto.data(), 1.0,
                     0.0, options.linalg_plan);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        const double target = (i == j) ? 1.0 : 0.0;
        const double residual = std::abs(oto[i * n_act + j] - target);
        if (!std::isfinite(residual)) {
          throw std::runtime_error(
              "MolecularDfMp2F12 same-root active occupied subspace overlap contains nonfinite "
              "entry");
        }
        same_root_err = std::max(same_root_err, residual);
      }
    }
    if (!std::isfinite(same_root_err) || same_root_err > 1.0e-7) {
      throw std::runtime_error(
          "MolecularDfMp2F12 same-root active occupied subspace mismatch: max|O^T O - I| = " +
          std::to_string(same_root_err));
    }
  }

  const bool has_rot = !options.active_occupied_rotation.empty();
  std::vector<double> weighted_f12_forces;
  std::vector<double> bar_active_occ_rot;
  if (has_rot || options.f12_orbital_weight_callback) {
    std::vector<double> u_eff(n_act * n_act, 0.0);
    if (has_rot) {
      if (options.active_occupied_rotation.size() != n_act * n_act) {
        throw std::invalid_argument(
            "MolecularDfMp2F12Options active_occupied_rotation must have size n_act * n_act");
      }
      tensor::cpu_gemm('N', 'N', n_act, n_act, n_act, o_align.data(),
                       options.active_occupied_rotation.data(), u_eff.data(), 1.0, 0.0,
                       options.linalg_plan);
    } else {
      // Keep callback-only orbital weights in canonical order even when reference_active_occ_mo
      // was supplied solely for same-root subspace verification.
      for (std::size_t i = 0; i < n_act; ++i) u_eff[i * n_act + i] = 1.0;
    }

    std::vector<double> u_full(n_occ * n_occ, 0.0);
    for (std::size_t i = 0; i < n_frz; ++i) u_full[i * n_occ + i] = 1.0;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t k = 0; k < n_act; ++k) {
        u_full[(n_frz + i) * n_occ + (n_frz + k)] = u_eff[i * n_act + k];
      }
    }
    std::vector<double> r_ri(n_ri * n_ri, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t k = 0; k < n_occ; ++k) r_ri[i * n_ri + k] = u_full[i * n_occ + k];
    }
    for (std::size_t p = n_occ; p < n_ri; ++p) r_ri[p * n_ri + p] = 1.0;

    auto rot_mat = [&](const std::vector<double>& a) {
      std::vector<double> ar(n_ri * n_ri, 0.0), out(n_ri * n_ri, 0.0);
      tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, a.data(), r_ri.data(), ar.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri, r_ri.data(), ar.data(), out.data(), 1.0, 0.0,
                       options.linalg_plan);
      return out;
    };
    const std::vector<double> fock_rot = rot_mat(fock_ri);
    const std::vector<double> exch_rot = rot_mat(exchange_ri);

    auto rot_by_occ = [&](const std::vector<std::vector<double>>& src,
                          std::vector<std::vector<double>>& mid_out) {
      mid_out.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
      for (std::size_t i = 0; i < n_occ; ++i) {
        tensor::cpu_gemm('N', 'N', n_aux, n_ri, n_ri, src[i].data(), r_ri.data(), mid_out[i].data(),
                         1.0, 0.0, options.linalg_plan);
      }
      std::vector<std::vector<double>> dst(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          const double uik = u_full[i * n_occ + k];
          if (uik == 0.0) continue;
          for (std::size_t idx = 0; idx < n_aux * n_ri; ++idx) {
            dst[k][idx] += uik * mid_out[i][idx];
          }
        }
      }
      return dst;
    };

    std::vector<std::vector<double>> mid_fit, mid_coul, mid_f12, mid_f12sq, mid_f12r, mid_comm;
    const auto fit_rot = rot_by_occ(state.fit_by_occ, mid_fit);
    const auto coul_rot = rot_by_occ(state.raw_coulomb_by_occ, mid_coul);
    const auto f12_rot = rot_by_occ(state.raw_f12_by_occ, mid_f12);
    const auto f12sq_rot = rot_by_occ(state.raw_f12_squared_by_occ, mid_f12sq);
    const auto f12r_rot = rot_by_occ(state.raw_f12_over_coulomb_by_occ, mid_f12r);
    const auto comm_rot = rot_by_occ(state.raw_double_commutator_by_occ, mid_comm);

    std::fill(orbital_f12_energies.begin(), orbital_f12_energies.end(), 0.0);
    for (std::size_t i = n_frz; i < n_occ; ++i) {
      std::fill(select_i.begin(), select_i.end(), 0.0);
      select_i[i] = 1.0;
      pair_aot::mp2_f12_diag_Inputs din{};
      din.exchange = exch_rot.data();
      din.fit_i = fit_rot[i].data();
      din.fock = fock_rot.data();
      din.metric_double_commutator = state.metric_double_commutator.data();
      din.metric_f12 = state.metric_f12.data();
      din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
      din.metric_f12_squared = state.metric_f12_squared.data();
      din.raw_coulomb_i = coul_rot[i].data();
      din.raw_double_commutator_i = comm_rot[i].data();
      din.raw_f12_i = f12_rot[i].data();
      din.raw_f12_over_coulomb_i = f12r_rot[i].data();
      din.raw_f12_squared_i = f12sq_rot[i].data();
      din.select_i = select_i.data();
      const auto dout =
          pair_aot::run_mp2_f12_diag_cpu(n_occ, n_vir, n_cabs, n_aux, din, pair_arena.data(),
                                         pair_arena.size(), &dispatch_mol_gemm);
      total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ, n_vir, n_cabs, n_aux);
      orbital_f12_energies[i - n_frz] += dout.pair_energy[0];

      for (std::size_t j = i + 1; j < n_occ; ++j) {
        std::fill(select_j.begin(), select_j.end(), 0.0);
        select_j[j] = 1.0;
        pair_aot::mp2_f12_offdiag_Inputs oin{};
        oin.exchange = exch_rot.data();
        oin.fit_i = fit_rot[i].data();
        oin.fit_j = fit_rot[j].data();
        oin.fock = fock_rot.data();
        oin.metric_double_commutator = state.metric_double_commutator.data();
        oin.metric_f12 = state.metric_f12.data();
        oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
        oin.metric_f12_squared = state.metric_f12_squared.data();
        oin.raw_coulomb_j = coul_rot[j].data();
        oin.raw_double_commutator_i = comm_rot[i].data();
        oin.raw_double_commutator_j = comm_rot[j].data();
        oin.raw_f12_i = f12_rot[i].data();
        oin.raw_f12_j = f12_rot[j].data();
        oin.raw_f12_over_coulomb_i = f12r_rot[i].data();
        oin.raw_f12_over_coulomb_j = f12r_rot[j].data();
        oin.raw_f12_squared_i = f12sq_rot[i].data();
        oin.raw_f12_squared_j = f12sq_rot[j].data();
        oin.select_i = select_i.data();
        oin.select_j = select_j.data();
        const auto oout =
            pair_aot::run_mp2_f12_offdiag_cpu(n_occ, n_vir, n_cabs, n_aux, oin, pair_arena.data(),
                                              pair_arena.size(), &dispatch_mol_gemm);
        total_work += pair_aot::mp2_f12_offdiag_contraction_work(n_occ, n_vir, n_cabs, n_aux);
        orbital_f12_energies[i - n_frz] += 0.5 * oout.pair_energy[0];
        orbital_f12_energies[j - n_frz] += 0.5 * oout.pair_energy[0];
      }
    }

    std::vector<double> orb_weights;
    if (options.f12_orbital_weight_callback) {
      orb_weights = options.f12_orbital_weight_callback(orbital_f12_energies);
    }
    if (options.compute_forces && !orb_weights.empty()) {
      if (orb_weights.size() != n_act) {
        throw std::invalid_argument(
            "MolecularDfMp2F12Options f12_orbital_weight_callback returned wrong size");
      }
      RiCotangentBundle w_cot_rot(n_occ, n_ri, n_aux);
      for (std::size_t i = n_frz; i < n_occ; ++i) {
        std::fill(select_i.begin(), select_i.end(), 0.0);
        select_i[i] = 1.0;
        const double wi = orb_weights[i - n_frz];
        if (wi != 0.0) {
          pair_aot::mp2_f12_diag_vjp_Inputs dv{};
          dv.bar_pair_energy = &wi;
          dv.exchange = exch_rot.data();
          dv.fit_i = fit_rot[i].data();
          dv.fock = fock_rot.data();
          dv.metric_double_commutator = state.metric_double_commutator.data();
          dv.metric_f12 = state.metric_f12.data();
          dv.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
          dv.metric_f12_squared = state.metric_f12_squared.data();
          dv.raw_coulomb_i = coul_rot[i].data();
          dv.raw_double_commutator_i = comm_rot[i].data();
          dv.raw_f12_i = f12_rot[i].data();
          dv.raw_f12_over_coulomb_i = f12r_rot[i].data();
          dv.raw_f12_squared_i = f12sq_rot[i].data();
          dv.select_i = select_i.data();
          const auto dv_out =
              pair_aot::run_mp2_f12_diag_vjp_cpu(n_occ, n_vir, n_cabs, n_aux, dv, pair_arena.data(),
                                                 pair_arena.size(), &dispatch_mol_gemm);
          total_work += pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ, n_vir, n_cabs, n_aux);
          add_vec(w_cot_rot.bar_fock, dv_out.bar_fock);
          add_vec(w_cot_rot.bar_exchange, dv_out.bar_exchange);
          add_occ_slice(w_cot_rot.bar_fit_corr, i, dv_out.bar_fit_i);
          add_occ_slice(w_cot_rot.bar_raw_coul_corr, i, dv_out.bar_raw_coulomb_i);
          add_occ_slice(w_cot_rot.bar_raw_f12, i, dv_out.bar_raw_f12_i);
          add_occ_slice(w_cot_rot.bar_raw_f12_sq, i, dv_out.bar_raw_f12_squared_i);
          add_occ_slice(w_cot_rot.bar_raw_f12_over_r, i, dv_out.bar_raw_f12_over_coulomb_i);
          add_occ_slice(w_cot_rot.bar_raw_comm, i, dv_out.bar_raw_double_commutator_i);
          add_vec(w_cot_rot.bar_metric_f12, dv_out.bar_metric_f12);
          add_vec(w_cot_rot.bar_metric_f12_sq, dv_out.bar_metric_f12_squared);
          add_vec(w_cot_rot.bar_metric_f12_over_r, dv_out.bar_metric_f12_over_coulomb);
          add_vec(w_cot_rot.bar_metric_comm, dv_out.bar_metric_double_commutator);
        }
        for (std::size_t j = i + 1; j < n_occ; ++j) {
          const double wij = 0.5 * (orb_weights[i - n_frz] + orb_weights[j - n_frz]);
          if (wij == 0.0) continue;
          std::fill(select_j.begin(), select_j.end(), 0.0);
          select_j[j] = 1.0;
          pair_aot::mp2_f12_offdiag_vjp_Inputs ov{};
          ov.bar_pair_energy = &wij;
          ov.exchange = exch_rot.data();
          ov.fit_i = fit_rot[i].data();
          ov.fit_j = fit_rot[j].data();
          ov.fock = fock_rot.data();
          ov.metric_double_commutator = state.metric_double_commutator.data();
          ov.metric_f12 = state.metric_f12.data();
          ov.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
          ov.metric_f12_squared = state.metric_f12_squared.data();
          ov.raw_coulomb_j = coul_rot[j].data();
          ov.raw_double_commutator_i = comm_rot[i].data();
          ov.raw_double_commutator_j = comm_rot[j].data();
          ov.raw_f12_i = f12_rot[i].data();
          ov.raw_f12_j = f12_rot[j].data();
          ov.raw_f12_over_coulomb_i = f12r_rot[i].data();
          ov.raw_f12_over_coulomb_j = f12r_rot[j].data();
          ov.raw_f12_squared_i = f12sq_rot[i].data();
          ov.raw_f12_squared_j = f12sq_rot[j].data();
          ov.select_i = select_i.data();
          ov.select_j = select_j.data();
          const auto ov_out = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
              n_occ, n_vir, n_cabs, n_aux, ov, pair_arena.data(), pair_arena.size(),
              &dispatch_mol_gemm);
          total_work += pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ, n_vir, n_cabs, n_aux);
          add_vec(w_cot_rot.bar_fock, ov_out.bar_fock);
          add_vec(w_cot_rot.bar_exchange, ov_out.bar_exchange);
          add_occ_slice(w_cot_rot.bar_fit_corr, i, ov_out.bar_fit_i);
          add_occ_slice(w_cot_rot.bar_fit_corr, j, ov_out.bar_fit_j);
          add_occ_slice(w_cot_rot.bar_raw_coul_corr, j, ov_out.bar_raw_coulomb_j);
          add_occ_slice(w_cot_rot.bar_raw_f12, i, ov_out.bar_raw_f12_i);
          add_occ_slice(w_cot_rot.bar_raw_f12, j, ov_out.bar_raw_f12_j);
          add_occ_slice(w_cot_rot.bar_raw_f12_sq, i, ov_out.bar_raw_f12_squared_i);
          add_occ_slice(w_cot_rot.bar_raw_f12_sq, j, ov_out.bar_raw_f12_squared_j);
          add_occ_slice(w_cot_rot.bar_raw_f12_over_r, i, ov_out.bar_raw_f12_over_coulomb_i);
          add_occ_slice(w_cot_rot.bar_raw_f12_over_r, j, ov_out.bar_raw_f12_over_coulomb_j);
          add_occ_slice(w_cot_rot.bar_raw_comm, i, ov_out.bar_raw_double_commutator_i);
          add_occ_slice(w_cot_rot.bar_raw_comm, j, ov_out.bar_raw_double_commutator_j);
          add_vec(w_cot_rot.bar_metric_f12, ov_out.bar_metric_f12);
          add_vec(w_cot_rot.bar_metric_f12_sq, ov_out.bar_metric_f12_squared);
          add_vec(w_cot_rot.bar_metric_f12_over_r, ov_out.bar_metric_f12_over_coulomb);
          add_vec(w_cot_rot.bar_metric_comm, ov_out.bar_metric_double_commutator);
        }
      }

      // Pull rotated RI cotangents back to canonical RI frame + exact bar_u_eff!
      RiCotangentBundle w_cot_can(n_occ, n_ri, n_aux);
      w_cot_can.bar_metric_f12 = w_cot_rot.bar_metric_f12;
      w_cot_can.bar_metric_f12_sq = w_cot_rot.bar_metric_f12_sq;
      w_cot_can.bar_metric_f12_over_r = w_cot_rot.bar_metric_f12_over_r;
      w_cot_can.bar_metric_comm = w_cot_rot.bar_metric_comm;
      std::vector<double> bar_r_ri(n_ri * n_ri, 0.0);
      std::vector<double> bar_u_full(n_occ * n_occ, 0.0);

      auto pullback_sym_mat = [&](const std::vector<double>& a_can,
                                  const std::vector<double>& bar_a_rot,
                                  std::vector<double>& bar_a_can) {
        std::vector<double> tmp(n_ri * n_ri, 0.0);
        tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, r_ri.data(), bar_a_rot.data(), tmp.data(), 1.0,
                         0.0, options.linalg_plan);
        tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, tmp.data(), r_ri.data(), bar_a_can.data(), 1.0,
                         1.0, options.linalg_plan);
        std::vector<double> bar_sum(n_ri * n_ri, 0.0);
        for (std::size_t p = 0; p < n_ri; ++p) {
          for (std::size_t q = 0; q < n_ri; ++q) {
            bar_sum[p * n_ri + q] = bar_a_rot[p * n_ri + q] + bar_a_rot[q * n_ri + p];
          }
        }
        std::vector<double> ar(n_ri * n_ri, 0.0);
        tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, a_can.data(), r_ri.data(), ar.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, ar.data(), bar_sum.data(), bar_r_ri.data(),
                         1.0, 1.0, options.linalg_plan);
      };
      pullback_sym_mat(fock_ri, w_cot_rot.bar_fock, w_cot_can.bar_fock);
      pullback_sym_mat(exchange_ri, w_cot_rot.bar_exchange, w_cot_can.bar_exchange);

      auto pullback_by_occ = [&](const std::vector<std::vector<double>>& src_can,
                                 const std::vector<std::vector<double>>& mid_arr,
                                 const std::vector<double>& bar_rot_all,
                                 std::vector<double>& bar_can_all) {
        std::vector<std::vector<double>> bar_rot_k(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
        for (std::size_t a = 0; a < n_aux; ++a) {
          for (std::size_t k = 0; k < n_occ; ++k) {
            std::copy_n(bar_rot_all.data() + (a * n_occ + k) * n_ri, n_ri,
                        bar_rot_k[k].data() + a * n_ri);
          }
        }
        std::vector<double> bar_mid_i(n_aux * n_ri, 0.0), bar_src_i(n_aux * n_ri, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          std::fill(bar_mid_i.begin(), bar_mid_i.end(), 0.0);
          for (std::size_t k = 0; k < n_occ; ++k) {
            double dot = 0.0;
            for (std::size_t idx = 0; idx < n_aux * n_ri; ++idx) {
              dot += mid_arr[i][idx] * bar_rot_k[k][idx];
            }
            bar_u_full[i * n_occ + k] += dot;
            const double uik = u_full[i * n_occ + k];
            if (uik == 0.0) continue;
            for (std::size_t idx = 0; idx < n_aux * n_ri; ++idx) {
              bar_mid_i[idx] += uik * bar_rot_k[k][idx];
            }
          }
          tensor::cpu_gemm('N', 'T', n_aux, n_ri, n_ri, bar_mid_i.data(), r_ri.data(),
                           bar_src_i.data(), 1.0, 0.0, options.linalg_plan);
          add_occ_slice(bar_can_all, i, bar_src_i.data());
          tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_aux, src_can[i].data(), bar_mid_i.data(),
                           bar_r_ri.data(), 1.0, 1.0, options.linalg_plan);
        }
      };
      pullback_by_occ(state.fit_by_occ, mid_fit, w_cot_rot.bar_fit_corr, w_cot_can.bar_fit_corr);
      pullback_by_occ(state.raw_coulomb_by_occ, mid_coul, w_cot_rot.bar_raw_coul_corr,
                      w_cot_can.bar_raw_coul_corr);
      pullback_by_occ(state.raw_f12_by_occ, mid_f12, w_cot_rot.bar_raw_f12, w_cot_can.bar_raw_f12);
      pullback_by_occ(state.raw_f12_squared_by_occ, mid_f12sq, w_cot_rot.bar_raw_f12_sq,
                      w_cot_can.bar_raw_f12_sq);
      pullback_by_occ(state.raw_f12_over_coulomb_by_occ, mid_f12r, w_cot_rot.bar_raw_f12_over_r,
                      w_cot_can.bar_raw_f12_over_r);
      pullback_by_occ(state.raw_double_commutator_by_occ, mid_comm, w_cot_rot.bar_raw_comm,
                      w_cot_can.bar_raw_comm);

      std::vector<double> bar_u_eff(n_act * n_act, 0.0);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t k = 0; k < n_act; ++k) {
          bar_u_eff[i * n_act + k] = bar_u_full[(n_frz + i) * n_occ + (n_frz + k)] +
                                     bar_r_ri[(n_frz + i) * n_ri + (n_frz + k)];
        }
      }
      bar_active_occ_rot.assign(n_act * n_act, 0.0);
      if (has_rot) {
        tensor::cpu_gemm('T', 'N', n_act, n_act, n_act, o_align.data(), bar_u_eff.data(),
                         bar_active_occ_rot.data(), 1.0, 0.0, options.linalg_plan);
      } else {
        bar_active_occ_rot = bar_u_eff;
      }

      bool used_ozaki_w = false;
      weighted_f12_forces = pullback_ri_cotangents_to_forces(bundle, w_cot_can, options.linalg_plan,
                                                             total_work, &used_ozaki_w);
    }
  }

  MolecularDfMp2F12Result result;
  result.hf_energy = state.hf_energy;
  result.cabs_singles_energy = cabs.energy;
  result.mp2_ordinary_energy = mp2_energy;
  result.f12_correction_energy = f12_energy;
  result.total_energy = result.hf_energy + result.cabs_singles_energy + result.mp2_ordinary_energy +
                        result.f12_correction_energy;
  result.is_unrestricted = false;
  result.n_occ = n_occ;
  result.n_vir = n_vir;
  result.n_occ_alpha = n_occ;
  result.n_occ_beta = n_occ;
  result.n_vir_alpha = n_vir;
  result.n_vir_beta = n_vir;
  result.n_cabs = n_cabs;
  result.n_aux = n_aux;
  result.n_aux_jk = n_aux_jk;
  result.n_obs_ao = state.n_obs_ao;
  result.scf_iterations = state.scf_iterations;
  result.cabs_max_residual = cabs_max_res;
  result.mo_coefficients_obs = state.mo_coefficients_obs;
  result.obs_overlap = state.obs_overlap;
  result.aux_tile_count_jk = state.aux_tile_count_jk;
  result.aux_tile_count_corr = state.aux_tile_count_corr;
  result.orbital_energies_obs = state.orbital_energies_obs;
  result.homo_energy = state.homo_energy;
  result.lumo_energy = state.lumo_energy;
  result.stability_restarts = state.stability_restarts;
  result.internal_stability = state.internal_stability;
  result.external_stability = state.external_stability;
  result.n_frozen_core = n_frz;
  result.frozen_occupied_indices = occ_space.frozen_indices;
  result.has_boundary_shell_gap = occ_space.has_boundary_shell_gap;
  result.boundary_shell_gap_eh = occ_space.boundary_shell_gap_eh;
  result.orbital_f12_energies = std::move(orbital_f12_energies);
  result.weighted_f12_forces = std::move(weighted_f12_forces);
  result.bar_active_occupied_rotation = std::move(bar_active_occ_rot);
  result.same_root_subspace_error = same_root_err;

  if (options.compute_forces) {
    bool used_ozaki = false;
    result.hf_forces = compute_df_rhf_forces(bundle.rhf, bundle.obs_system, bundle.jk_aux_system,
                                             options.linalg_plan);
    RiCotangentBundle cabs_cot(n_occ, n_ri, n_aux);
    cabs_cot.bar_fock = cabs.bar_fock;
    result.cabs_singles_forces = pullback_ri_cotangents_to_forces(
        bundle, cabs_cot, options.linalg_plan, total_work, &used_ozaki);
    result.mp2_ordinary_forces = pullback_ri_cotangents_to_forces(
        bundle, *mp2_cot_opt, options.linalg_plan, total_work, &used_ozaki);
    result.f12_correction_forces = pullback_ri_cotangents_to_forces(
        bundle, *f12_cot_opt, options.linalg_plan, total_work, &used_ozaki);
    result.used_ozaki_cabs_cotangent = used_ozaki;
    result.total_forces.assign(bundle.ncoord, 0.0);
    for (std::size_t c = 0; c < bundle.ncoord; ++c) {
      result.total_forces[c] = result.hf_forces[c] + result.cabs_singles_forces[c] +
                               result.mp2_ordinary_forces[c] + result.f12_correction_forces[c];
    }
  }

  result.contraction_work = total_work;
  return result;
}

}  // namespace generativeqc::f12
