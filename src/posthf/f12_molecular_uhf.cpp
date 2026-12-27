#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "f12/generated_f12_coulomb_fit_cpu.hpp"
#include "f12/generated_f12_mp2_opp_spin_cpu.hpp"
#include "f12/generated_f12_mp2_same_spin_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"
#include "tensor/cpu_linalg.hpp"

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

thread_local const tensor::CpuLinalgPlan* g_uhf_linalg_plan = nullptr;
thread_local bool g_uhf_use_compensated_gemm = false;

class ScopedUhfLinalgPlan {
 public:
  explicit ScopedUhfLinalgPlan(const tensor::CpuLinalgPlan& plan,
                               bool use_compensated_gemm = false) noexcept
      : previous_(g_uhf_linalg_plan), previous_compensated_(g_uhf_use_compensated_gemm) {
    g_uhf_linalg_plan = &plan;
    g_uhf_use_compensated_gemm = use_compensated_gemm;
  }
  ~ScopedUhfLinalgPlan() noexcept {
    g_uhf_linalg_plan = previous_;
    g_uhf_use_compensated_gemm = previous_compensated_;
  }
  ScopedUhfLinalgPlan(const ScopedUhfLinalgPlan&) = delete;
  ScopedUhfLinalgPlan& operator=(const ScopedUhfLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
  bool previous_compensated_;
};

// Under ill-conditioned inverse-Cholesky RI metrics (cond(J) ~ 1e10), fitted Coulomb
// amplitudes reach O(1e4..1e5) and robust DF F12 pair contractions cancel O(1e8..1e10)
// down to O(1). Portable double-double accumulation avoids O(1e-10 Ha) uncompensated
// scalar-GEMM rounding noise without affecting normal well-conditioned metrics.
void dispatch_uhf_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                       double alpha, const double* a, std::size_t lda, const double* b,
                       std::size_t ldb, double beta, double* c, std::size_t ldc) {
  if (g_uhf_use_compensated_gemm) {
    thread_local std::vector<double> a_buf;
    const double* a_rows = a;
    std::size_t a_stride = lda;
    if (trans_a) {
      a_buf.resize(m * k);
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
          a_buf[i * k + p] = a[p * lda + i];
        }
      }
      a_rows = a_buf.data();
      a_stride = k;
    }
    thread_local std::vector<double> b_buf;
    const double* b_rows = b;
    std::size_t b_stride = ldb;
    if (!trans_b) {
      b_buf.resize(n * k);
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t p = 0; p < k; ++p) {
          b_buf[j * k + p] = b[p * ldb + j];
        }
      }
      b_rows = b_buf.data();
      b_stride = k;
    }
    for (std::size_t i = 0; i < m; ++i) {
      const double* ar = a_rows + i * a_stride;
      for (std::size_t j = 0; j < n; ++j) {
        const double* br = b_rows + j * b_stride;
        CompensatedDouble acc{};
        for (std::size_t p = 0; p < k; ++p) {
          dd_fma(acc, ar[p], br[p]);
        }
        const double sum = acc.hi + acc.lo;
        c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * sum;
      }
    }
    return;
  }
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_uhf_linalg_plan != nullptr ? *g_uhf_linalg_plan : default_plan;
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

void validate_matching_atoms_uhf(const core::System& a, const core::System& b, const char* label) {
  if (a.atoms.size() != b.atoms.size() || a.atoms.empty()) {
    throw std::invalid_argument(std::string("OBS and ") + label + " atom count mismatch");
  }
  for (std::size_t i = 0; i < a.atoms.size(); ++i) {
    if (a.atoms[i].atomic_number != b.atoms[i].atomic_number) {
      throw std::invalid_argument(std::string("OBS and ") + label + " atomic number mismatch");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (std::abs(a.atoms[i].position[axis] - b.atoms[i].position[axis]) > 1.0e-12) {
        throw std::invalid_argument(std::string("OBS and ") + label + " geometry mismatch");
      }
    }
  }
}

// Factor an F12 Coulomb metric (#3529): use the shared full-rank RI inverse-Cholesky
// whitener in the default regime (<= 1e-10) and preserve explicit spectral truncation (> 1e-10).
integrals::DensityFittingMetricFactor factor_uhf_f12_coulomb_metric(
    const std::vector<double>& metric, std::size_t naux, double metric_relative_threshold,
    bool retain_eigenpairs, const tensor::CpuLinalgPlan& plan) {
  if (metric_relative_threshold <= 1.0e-10) {
    return integrals::factor_density_fitting_metric_ri_whitener(
        metric, naux, metric_relative_threshold, /*retry_relative_threshold=*/1.0e-12,
        /*residual_tolerance=*/2.0e-7, retain_eigenpairs, plan);
  }
  return integrals::factor_density_fitting_metric(metric, naux, metric_relative_threshold);
}

void apply_uhf_coulomb_metric_inverse(const integrals::DensityFittingMetricFactor& factor,
                                      const double* rhs, std::size_t cols, double* out,
                                      double alpha, double beta,
                                      const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = factor.dimension;
  if (cols == 0 || naux == 0) return;
  // Match the RHF inverse-Cholesky compensated path when cond(J) > 1e7 so
  // W^T (W * rhs) avoids FP64 cancellation on ill-conditioned RI/JKFIT metrics.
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

std::vector<double> uhf_coulomb_metric_inverse_pullback(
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

std::vector<double> uhf_coulomb_metric_whitener_pullback(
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

std::vector<double> uhf_coulomb_metric_cholesky_gram_pullback(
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

struct DfUhfResult {
  double total_energy{0.0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_mo{0};
  std::size_t nbf{0};
  std::size_t naux{0};
  std::size_t iterations{0};
  std::size_t stability_restarts{0};
  double metric_relative_threshold{1.0e-10};
  double homo_energy{0.0};
  double lumo_energy{0.0};
  double homo_energy_alpha{0.0};
  double homo_energy_beta{0.0};
  bool has_spin_resolved_homo{false};
  double s_squared{0.0};
  double spin_contamination{0.0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::vector<double> mo_alpha;    // [nbf, n_mo]
  std::vector<double> mo_beta;     // [nbf, n_mo]
  std::vector<double> eps_alpha;   // [n_mo]
  std::vector<double> eps_beta;    // [n_mo]
  std::vector<double> b_mo_alpha;  // [naux, n_mo, n_mo] whitened JK DF tensor in alpha MO basis
  std::vector<double> b_mo_beta;   // [naux, n_mo, n_mo] whitened JK DF tensor in beta MO basis
  integrals::IntegralData one_e;
  integrals::DensityFittingIntegralData df;
  integrals::DensityFittingMetricFactor metric_factor;
};

DfUhfResult run_open_shell_df_uhf(const core::System& obs_system, const core::System& df_aux_system,
                                  bool include_derivatives,
                                  const MolecularDfMp2F12Options& options) {
  if (obs_system.multiplicity < 1) {
    throw std::invalid_argument("DF-UHF requires multiplicity >= 1");
  }
  // Delegate open-shell DF-UHF SCF (plus optional alpha/beta cross-basis density warm-start,
  // Seeger-Pople internal UHF stability checking with downhill restarts, and exact <S^2>)
  // to the single native stability solver (#3588 2.2b).
  scf::DfUhfStabilitySolveOptions scf_opts{};
  scf_opts.metric_relative_threshold = options.metric_relative_threshold;
  scf_opts.scf_energy_tolerance = options.scf_energy_tolerance;
  scf_opts.scf_orthonormal_commutator_tolerance =
      std::min(1.0e-9, std::max(1.0e-12, 0.1 * options.scf_density_tolerance));
  scf_opts.scf_max_iterations = options.scf_max_iterations;
  scf_opts.check_internal_stability = options.enforce_internal_stability;
  scf_opts.follow_instability = options.enforce_internal_stability;
  std::vector<double> zero_beta_density;
  if (!options.initial_density_alpha.empty() && !options.initial_density_beta.empty()) {
    scf_opts.initial_density_alpha = &options.initial_density_alpha;
    scf_opts.initial_density_beta = &options.initial_density_beta;
  } else if (!options.initial_density_alpha.empty() && options.initial_density_beta.empty()) {
    int n_elec = obs_system.electron_count;
    if (n_elec <= 0) {
      int z_sum = 0;
      for (const auto& a : obs_system.atoms) z_sum += (a.atomic_number - a.ecp_core);
      n_elec = z_sum - obs_system.charge;
    }
    const int n_unpaired = static_cast<int>(obs_system.multiplicity) - 1;
    if (n_elec == n_unpaired) {
      // Zero-beta UHF state (e.g. triplet H2): preserve the alpha-only caller seed with a zero
      // beta density matrix instead of silently dropping it.
      zero_beta_density.assign(options.initial_density_alpha.size(), 0.0);
      scf_opts.initial_density_alpha = &options.initial_density_alpha;
      scf_opts.initial_density_beta = &zero_beta_density;
    } else {
      throw std::invalid_argument(
          "DF-UHF initial_density_alpha supplied without initial_density_beta for nonzero beta "
          "occupation");
    }
  } else if (options.initial_density_alpha.empty() && !options.initial_density_beta.empty()) {
    throw std::invalid_argument(
        "DF-UHF initial_density_beta supplied without initial_density_alpha");
  }
  scf_opts.stability = options.stability_options;
  scf_opts.stability.linalg_plan = options.linalg_plan;
  scf_opts.linalg_plan = options.linalg_plan;

  const auto solved = scf::run_df_uhf_with_stability_cpu(obs_system, df_aux_system, scf_opts);
  const std::size_t n_occ_alpha = solved.n_occ_a;
  const std::size_t n_occ_beta = solved.n_occ_b;
  const std::size_t n_mo = solved.n_mo;
  const std::size_t nbf = solved.nbf;
  if (n_mo <= n_occ_alpha) {
    throw std::invalid_argument("OBS has insufficient linearly independent orbitals for UHF");
  }
  if (include_derivatives && n_mo < nbf) {
    throw std::runtime_error(
        "DF-UHF analytic forces with discarded OBS overlap modes are unsupported "
        "(retained-subspace rotation contribution would be omitted)");
  }

  auto one_e = integrals::build_integrals(obs_system, include_derivatives, false);
  std::size_t naux = 0;
  std::vector<double> b_mo_alpha, b_mo_beta;
  integrals::DensityFittingIntegralData df;
  integrals::DensityFittingMetricFactor metric_factor;
  if (include_derivatives) {
    df = integrals::build_density_fitting_integrals(obs_system, df_aux_system, false, 0.0);
    naux = df.naux;
    metric_factor =
        factor_uhf_f12_coulomb_metric(df.metric, naux, options.metric_relative_threshold,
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
    b_mo_alpha.assign(naux * n_mo * n_mo, 0.0);
    b_mo_beta.assign(naux * n_mo * n_mo, 0.0);
    std::vector<double> half(nbf * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_tensor.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, solved.c_alpha.data(), half.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, solved.c_alpha.data(), half.data(),
                       b_mo_alpha.data() + p * n_mo * n_mo, 1.0, 0.0, options.linalg_plan);
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, solved.c_beta.data(), half.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, solved.c_beta.data(), half.data(),
                       b_mo_beta.data() + p * n_mo * n_mo, 1.0, 0.0, options.linalg_plan);
    }
  }

  double homo_e = n_occ_alpha > 0 ? solved.eps_alpha[n_occ_alpha - 1] : 0.0;
  if (n_occ_beta > 0) {
    homo_e = (n_occ_alpha > 0) ? std::max(homo_e, solved.eps_beta[n_occ_beta - 1])
                               : solved.eps_beta[n_occ_beta - 1];
  }
  double lumo_e = (n_occ_alpha < n_mo) ? solved.eps_alpha[n_occ_alpha] : 0.0;
  if (n_occ_beta < n_mo) {
    lumo_e = (n_occ_alpha < n_mo) ? std::min(lumo_e, solved.eps_beta[n_occ_beta])
                                  : solved.eps_beta[n_occ_beta];
  }

  DfUhfResult out;
  out.total_energy = solved.total_energy;
  out.n_occ_alpha = n_occ_alpha;
  out.n_occ_beta = n_occ_beta;
  out.n_mo = n_mo;
  out.nbf = nbf;
  out.naux = naux;
  out.iterations = solved.scf_iterations;
  out.stability_restarts = solved.stability_restarts;
  out.metric_relative_threshold = options.metric_relative_threshold;
  out.homo_energy = homo_e;
  out.lumo_energy = lumo_e;
  out.homo_energy_alpha = n_occ_alpha > 0 ? solved.eps_alpha[n_occ_alpha - 1] : 0.0;
  out.homo_energy_beta = n_occ_beta > 0 ? solved.eps_beta[n_occ_beta - 1] : 0.0;
  out.has_spin_resolved_homo = (n_occ_alpha > 0 && n_occ_beta > 0);
  out.s_squared = solved.s_squared;
  out.spin_contamination = solved.delta_s_squared;
  if (options.enforce_internal_stability) {
    out.internal_stability = solved.stability;
  }
  out.mo_alpha = solved.c_alpha;
  out.mo_beta = solved.c_beta;
  out.eps_alpha = solved.eps_alpha;
  out.eps_beta = solved.eps_beta;
  out.b_mo_alpha = std::move(b_mo_alpha);
  out.b_mo_beta = std::move(b_mo_beta);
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

std::vector<std::vector<double>> transform_occ_ri_three_center_uhf(
    const std::vector<double>& ao_three_center, std::size_t n_ao, std::size_t n_aux,
    const std::vector<double>& c_occ_ri, const std::vector<double>& c_ri, std::size_t n_occ,
    std::size_t n_ri, const tensor::CpuLinalgPlan& plan) {
  std::vector<std::vector<double>> by_occ(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
  if (n_occ == 0) {
    return by_occ;
  }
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

struct FullMolecularUhfF12Bundle {
  PreparedMolecularUhfF12State state;
  bool has_derivatives{false};
  bool separate_jk{false};
  std::size_t n_obs_ao{0};
  std::size_t n_cabs_ao{0};
  std::size_t n_ri_ao{0};
  std::size_t n_mo_obs{0};
  std::size_t ncoord{0};
  double metric_relative_threshold{1.0e-10};
  tensor::CpuLinalgPlan linalg_plan{};

  core::System obs_system;
  core::System ri_system;
  core::System jk_aux_system;
  core::System df_aux_system;
  integrals::FittedSlater slater{};

  DfUhfResult uhf;
  integrals::IntegralData ri_one_e;
  integrals::DensityFittingIntegralData df_coul_jk;
  integrals::DensityFittingIntegralData df_coul_corr_storage;
  integrals::DensityFittingMetricFactor coul_metric_jk;
  integrals::DensityFittingMetricFactor coul_metric_corr_storage;

  // Shared spin-independent CABS+ frame anchored to C_alpha (since span(C_alpha) == span(C_beta)).
  std::vector<double> s_ox;
  std::vector<double> m_proj;
  tensor::CpuSymmetricEigenResult cabs_eig;
  std::vector<std::size_t> kept_cabs;
  std::vector<double> v_cabs;
  std::vector<double> mv;
  std::vector<double> c_ri_alpha;
  std::vector<double> c_ri_beta;
  std::vector<double> c_occ_ri_alpha;
  std::vector<double> c_occ_ri_beta;

  std::vector<double> raw_coulomb_jk_occ_alpha;
  std::vector<double> raw_coulomb_jk_occ_beta;
  std::vector<double> raw_coulomb_corr_occ_alpha;
  std::vector<double> raw_coulomb_corr_occ_beta;
  std::vector<double> jk_total_charge;  // [n_aux_jk] = tr_oo(fit_alpha) + tr_oo(fit_beta)

  std::vector<double> raw_coul_obs_alpha;
  std::vector<double> b_mo_corr_alpha;
  std::vector<double> fit_coul_obs_alpha;
  std::vector<double> raw_coul_obs_beta;
  std::vector<double> b_mo_corr_beta;
  std::vector<double> fit_coul_obs_beta;

  const integrals::DensityFittingIntegralData& df_coul_corr() const noexcept {
    return separate_jk ? df_coul_corr_storage : df_coul_jk;
  }
  const integrals::DensityFittingMetricFactor& coul_metric_corr() const noexcept {
    return separate_jk ? coul_metric_corr_storage : coul_metric_jk;
  }
};

}  // namespace detail

namespace {

using detail::FullMolecularUhfF12Bundle;

void populate_uhf_obs_corr_df(FullMolecularUhfF12Bundle& bundle,
                              const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_aux = bundle.state.n_aux;
  const std::size_t n_obs_ao = bundle.n_obs_ao;
  const std::size_t n_ri_ao = bundle.n_ri_ao;
  const std::size_t n_mo = bundle.n_mo_obs;
  const auto& df_corr = bundle.df_coul_corr();
  const auto& metric_corr = bundle.coul_metric_corr();
  auto build_spin = [&](const std::vector<double>& c_obs, std::vector<double>& raw_out,
                        std::vector<double>& b_out, std::vector<double>& fit_out) {
    raw_out.assign(n_aux * n_mo * n_mo, 0.0);
    std::vector<double> ao_slice(n_obs_ao * n_obs_ao, 0.0);
    std::vector<double> half(n_obs_ao * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
          ao_slice[mu * n_obs_ao + nu] = df_corr.three_center[(mu * n_ri_ao + nu) * n_aux + p];
        }
      }
      tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo, n_obs_ao, ao_slice.data(), c_obs.data(),
                       half.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_obs_ao, c_obs.data(), half.data(),
                       raw_out.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
    }
    b_out.assign(n_aux * n_mo * n_mo, 0.0);
    fit_out.assign(n_aux * n_mo * n_mo, 0.0);
    const std::size_t cols = n_mo * n_mo;
    if (metric_corr.used_inverse_cholesky && cols > 0 && n_aux > 0) {
      // Preserve double-double precision for W * raw_out and W^T (W * raw_out)
      // when cond(J) > 1e7, matching apply_uhf_coulomb_metric_inverse within a
      // bounded 4 MiB panel buffer.
      const double* w = metric_corr.inverse_square_root.data();
      constexpr std::size_t kScratchBytes = 4ULL * 1024ULL * 1024ULL;
      const std::size_t max_block_cols =
          std::max<std::size_t>(1, kScratchBytes / (n_aux * sizeof(CompensatedDouble)));
      std::vector<CompensatedDouble> whitened_blk(n_aux * std::min(cols, max_block_cols));
      for (std::size_t c0 = 0; c0 < cols; c0 += max_block_cols) {
        const std::size_t blk = std::min(max_block_cols, cols - c0);
        for (std::size_t p = 0; p < n_aux; ++p) {
          const double* wp = w + p * n_aux;
          CompensatedDouble* w_row = whitened_blk.data() + p * blk;
          double* b_row = b_out.data() + p * cols + c0;
          for (std::size_t j = 0; j < blk; ++j) {
            CompensatedDouble acc{};
            const std::size_t c = c0 + j;
            for (std::size_t q = 0; q <= p; ++q) {
              if (wp[q] != 0.0) dd_fma(acc, wp[q], raw_out[q * cols + c]);
            }
            w_row[j] = acc;
            b_row[j] = acc.hi + acc.lo;
          }
        }
        for (std::size_t q = 0; q < n_aux; ++q) {
          double* fit_row = fit_out.data() + q * cols + c0;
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
    } else {
      tensor::cpu_gemm('N', 'N', n_aux, cols, n_aux, metric_corr.inverse_square_root.data(),
                       raw_out.data(), b_out.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_aux, cols, n_aux, metric_corr.inverse_square_root.data(),
                       b_out.data(), fit_out.data(), 1.0, 0.0, plan);
    }
  };
  build_spin(bundle.state.mo_coefficients_obs_alpha, bundle.raw_coul_obs_alpha,
             bundle.b_mo_corr_alpha, bundle.fit_coul_obs_alpha);
  build_spin(bundle.state.mo_coefficients_obs_beta, bundle.raw_coul_obs_beta, bundle.b_mo_corr_beta,
             bundle.fit_coul_obs_beta);
}

FullMolecularUhfF12Bundle build_full_molecular_uhf_f12_bundle(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, bool include_derivatives,
    const MolecularDfMp2F12Options& options, bool build_obs_corr_df = false) {
  validate_matching_atoms_uhf(obs_system, cabs_system, "CABS");
  validate_matching_atoms_uhf(obs_system, df_aux_system, "DF auxiliary");
  integrals::validate_f12_ecp_assignment(obs_system, cabs_system, df_aux_system);
  const bool separate_jk = (options.df_jk_aux_system != nullptr);
  const core::System& jk_aux_system = separate_jk ? *options.df_jk_aux_system : df_aux_system;
  if (separate_jk) {
    validate_matching_atoms_uhf(obs_system, jk_aux_system, "DF JK auxiliary");
    integrals::validate_f12_ecp_assignment(obs_system, cabs_system, jk_aux_system);
  }
  if (!std::isfinite(options.slater_beta) || options.slater_beta <= 0.0) {
    throw std::invalid_argument("slater_beta must be finite and positive");
  }
  if (!std::isfinite(options.cabs_eigenvalue_threshold) ||
      options.cabs_eigenvalue_threshold < 0.0) {
    throw std::invalid_argument("cabs_eigenvalue_threshold must be finite and non-negative");
  }

  // Enforce caller host-RAM budget in bytes before dense UHF RI 3-center allocations.
  {
    const std::size_t mib_bytes =
        (options.host_budget_mib > (std::numeric_limits<std::size_t>::max() >> 20))
            ? std::numeric_limits<std::size_t>::max()
            : (options.host_budget_mib << 20);
    std::size_t host_budget_bytes = 0;
    if (options.host_memory_budget_bytes > 0 && mib_bytes > 0) {
      host_budget_bytes = std::min(options.host_memory_budget_bytes, mib_bytes);
    } else {
      host_budget_bytes =
          (options.host_memory_budget_bytes > 0) ? options.host_memory_budget_bytes : mib_bytes;
    }
    if (host_budget_bytes > 0) {
      const std::size_t preflight_n_ri_ao =
          molecule::ao_count(obs_system) + molecule::ao_count(cabs_system);
      const std::size_t max_naux =
          std::max(molecule::ao_count(jk_aux_system), molecule::ao_count(df_aux_system));
      const std::size_t allowed = (host_budget_bytes / 5) * 4 + ((host_budget_bytes % 5) * 4) / 5;
      const std::size_t required_bytes =
          2 * sizeof(double) * preflight_n_ri_ao * preflight_n_ri_ao * max_naux;
      if (required_bytes > allowed) {
        throw HostBudgetCapacityError("f12_uhf_panel", required_bytes, allowed);
      }
    }
  }

  FullMolecularUhfF12Bundle bundle;
  bundle.has_derivatives = include_derivatives;
  bundle.separate_jk = separate_jk;
  bundle.ncoord = obs_system.atoms.size() * 3;
  bundle.metric_relative_threshold = options.metric_relative_threshold;
  bundle.linalg_plan = options.linalg_plan;

  bundle.uhf = run_open_shell_df_uhf(obs_system, jk_aux_system, include_derivatives, options);
  const std::size_t n_obs_ao = bundle.uhf.nbf;
  const std::size_t n_mo_obs = bundle.uhf.n_mo;
  const std::size_t n_occ_a = bundle.uhf.n_occ_alpha;
  const std::size_t n_occ_b = bundle.uhf.n_occ_beta;
  const std::size_t n_vir_a = n_mo_obs - n_occ_a;
  const std::size_t n_vir_b = n_mo_obs - n_occ_b;

  // Build union RI system = OBS shells followed by CABS shells (both are already validated and
  // normalized; do NOT call validate_and_normalize again or contracted shells double-normalize!).
  core::System ri_system = obs_system;
  ri_system.shells.insert(ri_system.shells.end(), cabs_system.shells.begin(),
                          cabs_system.shells.end());

  bundle.ri_one_e = integrals::build_integrals(ri_system, include_derivatives, false);
  const std::size_t n_ri_ao = bundle.ri_one_e.nbf;
  if (n_ri_ao <= n_obs_ao && !options.allow_empty_cabs) {
    throw std::invalid_argument("CABS system must contain at least one basis function");
  }
  const std::size_t n_cabs_ao = n_ri_ao - n_obs_ao;
  bundle.n_obs_ao = n_obs_ao;
  bundle.n_cabs_ao = n_cabs_ao;
  bundle.n_ri_ao = n_ri_ao;
  bundle.n_mo_obs = n_mo_obs;

  std::size_t n_cabs = 0;
  std::size_t n_ri = n_mo_obs;
  std::vector<double> c_cabs_top;
  if (n_cabs_ao > 0) {
    // Shared spin-independent CABS+ orthogonalization anchored to C_alpha.
    bundle.s_ox.assign(n_obs_ao * n_cabs_ao, 0.0);
    std::vector<double> s_xx(n_cabs_ao * n_cabs_ao, 0.0);
    for (std::size_t i = 0; i < n_obs_ao; ++i) {
      for (std::size_t j = 0; j < n_cabs_ao; ++j) {
        bundle.s_ox[i * n_cabs_ao + j] = bundle.ri_one_e.overlap[i * n_ri_ao + (n_obs_ao + j)];
      }
    }
    for (std::size_t i = 0; i < n_cabs_ao; ++i) {
      for (std::size_t j = 0; j < n_cabs_ao; ++j) {
        s_xx[i * n_cabs_ao + j] =
            bundle.ri_one_e.overlap[(n_obs_ao + i) * n_ri_ao + (n_obs_ao + j)];
      }
    }
    bundle.m_proj.assign(n_mo_obs * n_cabs_ao, 0.0);
    tensor::cpu_gemm('T', 'N', n_mo_obs, n_cabs_ao, n_obs_ao, bundle.uhf.mo_alpha.data(),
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
      throw std::runtime_error("CABS+ complement has zero linearly independent functions");
    }
    n_ri = n_mo_obs + n_cabs;
  }

  c_cabs_top.assign(n_obs_ao * n_cabs, 0.0);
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
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_cabs, n_mo_obs, bundle.uhf.mo_alpha.data(),
                     bundle.mv.data(), c_cabs_top.data(), -1.0, 0.0, options.linalg_plan);
  }

  auto assemble_c_ri = [&](const std::vector<double>& c_obs, std::size_t n_occ_s,
                           std::vector<double>& c_ri_out, std::vector<double>& c_occ_out) {
    c_ri_out.assign(n_ri_ao * n_ri, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t p = 0; p < n_mo_obs; ++p) {
        c_ri_out[mu * n_ri + p] = c_obs[mu * n_mo_obs + p];
      }
      for (std::size_t c = 0; c < n_cabs; ++c) {
        c_ri_out[mu * n_ri + (n_mo_obs + c)] = c_cabs_top[mu * n_cabs + c];
      }
    }
    for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
      for (std::size_t c = 0; c < n_cabs; ++c) {
        c_ri_out[(n_obs_ao + mu) * n_ri + (n_mo_obs + c)] = bundle.v_cabs[mu * n_cabs + c];
      }
    }
    c_occ_out.assign(n_ri_ao * n_occ_s, 0.0);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        c_occ_out[mu * n_occ_s + i] = c_ri_out[mu * n_ri + i];
      }
    }
  };
  assemble_c_ri(bundle.uhf.mo_alpha, n_occ_a, bundle.c_ri_alpha, bundle.c_occ_ri_alpha);
  assemble_c_ri(bundle.uhf.mo_beta, n_occ_b, bundle.c_ri_beta, bundle.c_occ_ri_beta);

  // Transform H_core_ri for alpha and beta, plus cross-overlap S_ab = C_ri_alpha^T S_ri C_ri_beta.
  auto transform_sym = [&](const std::vector<double>& mat_ao, const std::vector<double>& cl,
                           const std::vector<double>& cr) {
    std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
    std::vector<double> out(n_ri * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, mat_ao.data(), cr.data(), tmp.data(), 1.0,
                     0.0, options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, cl.data(), tmp.data(), out.data(), 1.0, 0.0,
                     options.linalg_plan);
    return out;
  };
  auto& state = bundle.state;
  state.hcore_ri_alpha = transform_sym(bundle.ri_one_e.hcore, bundle.c_ri_alpha, bundle.c_ri_alpha);
  state.hcore_ri_beta = transform_sym(bundle.ri_one_e.hcore, bundle.c_ri_beta, bundle.c_ri_beta);
  state.cross_overlap_ri =
      transform_sym(bundle.ri_one_e.overlap, bundle.c_ri_alpha, bundle.c_ri_beta);

  // Build JK and correlation Coulomb DF integrals on RI space.
  bundle.df_coul_jk =
      integrals::build_density_fitting_integrals(ri_system, jk_aux_system, false, 0.0);
  const std::size_t n_aux_jk = bundle.df_coul_jk.naux;
  bundle.coul_metric_jk = factor_uhf_f12_coulomb_metric(bundle.df_coul_jk.metric, n_aux_jk,
                                                        options.metric_relative_threshold,
                                                        include_derivatives, options.linalg_plan);

  if (separate_jk) {
    bundle.df_coul_corr_storage =
        integrals::build_density_fitting_integrals(ri_system, df_aux_system, false, 0.0);
    bundle.coul_metric_corr_storage = factor_uhf_f12_coulomb_metric(
        bundle.df_coul_corr_storage.metric, bundle.df_coul_corr_storage.naux,
        options.metric_relative_threshold, include_derivatives, options.linalg_plan);
  }
  const auto& df_coul_corr = bundle.df_coul_corr();
  const auto& coul_metric_corr = bundle.coul_metric_corr();
  const std::size_t n_aux = df_coul_corr.naux;
  state.used_inverse_cholesky_whitening =
      bundle.coul_metric_jk.used_inverse_cholesky || coul_metric_corr.used_inverse_cholesky;

  // Full-RI JK Coulomb integrals [n_aux_jk, n_ri, n_ri] for alpha and beta.
  auto transform_full_ri = [&](const std::vector<double>& ao_3c, std::size_t n_a,
                               const std::vector<double>& c_ri) {
    std::vector<double> out(n_a * n_ri * n_ri, 0.0);
    std::vector<double> ao_slice(n_ri_ao * n_ri_ao, 0.0);
    std::vector<double> half(n_ri_ao * n_ri, 0.0);
    for (std::size_t a = 0; a < n_a; ++a) {
      for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
          ao_slice[mu * n_ri_ao + nu] = ao_3c[(mu * n_ri_ao + nu) * n_a + a];
        }
      }
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), c_ri.data(), half.data(),
                       1.0, 0.0, options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri_ao, c_ri.data(), half.data(),
                       out.data() + a * n_ri * n_ri, 1.0, 0.0, options.linalg_plan);
    }
    return out;
  };
  state.raw_coulomb_all_alpha =
      transform_full_ri(bundle.df_coul_jk.three_center, n_aux_jk, bundle.c_ri_alpha);
  state.raw_coulomb_all_beta =
      transform_full_ri(bundle.df_coul_jk.three_center, n_aux_jk, bundle.c_ri_beta);

  auto slice_and_fit_jk = [&](const std::vector<double>& raw_all, std::size_t n_occ_s,
                              std::vector<double>& raw_occ_out, std::vector<double>& fit_occ_out) {
    raw_occ_out.assign(n_aux_jk * n_occ_s * n_ri, 0.0);
    fit_occ_out.assign(n_aux_jk * n_occ_s * n_ri, 0.0);
    if (n_occ_s == 0) return;
    for (std::size_t a = 0; a < n_aux_jk; ++a) {
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        std::copy_n(raw_all.data() + (a * n_ri + i) * n_ri, n_ri,
                    raw_occ_out.data() + (a * n_occ_s + i) * n_ri);
      }
    }
    apply_uhf_coulomb_metric_inverse(bundle.coul_metric_jk, raw_occ_out.data(), n_occ_s * n_ri,
                                     fit_occ_out.data(), 1.0, 0.0, options.linalg_plan);
  };
  slice_and_fit_jk(state.raw_coulomb_all_alpha, n_occ_a, bundle.raw_coulomb_jk_occ_alpha,
                   state.fit_occ_alpha);
  slice_and_fit_jk(state.raw_coulomb_all_beta, n_occ_b, bundle.raw_coulomb_jk_occ_beta,
                   state.fit_occ_beta);

  // Spin-resolved extended DF Fock & exchange in alpha/beta RI frames.
  bundle.jk_total_charge.assign(n_aux_jk, 0.0);
  for (std::size_t a = 0; a < n_aux_jk; ++a) {
    double q = 0.0;
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      q += state.fit_occ_alpha[(a * n_occ_a + i) * n_ri + i];
    }
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      q += state.fit_occ_beta[(a * n_occ_b + i) * n_ri + i];
    }
    bundle.jk_total_charge[a] = q;
  }
  auto build_extended_fock =
      [&](const std::vector<double>& hcore_ri, const std::vector<double>& raw_all,
          const std::vector<double>& raw_occ, const std::vector<double>& fit_occ,
          std::size_t n_occ_s, std::vector<double>& fock_out, std::vector<double>& ex_out) {
        ex_out.assign(n_ri * n_ri, 0.0);
        if (n_occ_s > 0) {
          tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_aux_jk * n_occ_s, fit_occ.data(), raw_occ.data(),
                           ex_out.data(), 1.0, 0.0, options.linalg_plan);
        }
        std::vector<double> j_ri(n_ri * n_ri, 0.0);
        tensor::cpu_gemv('T', n_aux_jk, n_ri * n_ri, raw_all.data(), bundle.jk_total_charge.data(),
                         j_ri.data(), 1.0, 0.0, options.linalg_plan);
        fock_out.resize(n_ri * n_ri);
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) {
          fock_out[k] = hcore_ri[k] + j_ri[k] - ex_out[k];
        }
      };
  build_extended_fock(state.hcore_ri_alpha, state.raw_coulomb_all_alpha,
                      bundle.raw_coulomb_jk_occ_alpha, state.fit_occ_alpha, n_occ_a,
                      state.fock_ri_alpha, state.exchange_ri_alpha);
  build_extended_fock(state.hcore_ri_beta, state.raw_coulomb_all_beta,
                      bundle.raw_coulomb_jk_occ_beta, state.fit_occ_beta, n_occ_b,
                      state.fock_ri_beta, state.exchange_ri_beta);

  // Correlation Coulomb occupied-left raw & fit tensors for alpha and beta.
  auto build_corr_occ = [&](const std::vector<double>& c_occ_ri, const std::vector<double>& c_ri,
                            std::size_t n_occ_s, std::vector<double>& raw_flat_out,
                            std::vector<std::vector<double>>& raw_by_occ,
                            std::vector<std::vector<double>>& fit_by_occ) {
    raw_by_occ =
        transform_occ_ri_three_center_uhf(df_coul_corr.three_center, n_ri_ao, n_aux, c_occ_ri, c_ri,
                                          n_occ_s, n_ri, options.linalg_plan);
    raw_flat_out.assign(n_aux * n_occ_s * n_ri, 0.0);
    fit_by_occ.assign(n_occ_s, std::vector<double>(n_aux * n_ri, 0.0));
    if (n_occ_s == 0) return;
    for (std::size_t i = 0; i < n_occ_s; ++i) {
      apply_uhf_coulomb_metric_inverse(coul_metric_corr, raw_by_occ[i].data(), n_ri,
                                       fit_by_occ[i].data(), 1.0, 0.0, options.linalg_plan);
      for (std::size_t a = 0; a < n_aux; ++a) {
        std::copy_n(raw_by_occ[i].data() + a * n_ri, n_ri,
                    raw_flat_out.data() + (a * n_occ_s + i) * n_ri);
      }
    }
  };
  build_corr_occ(bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a,
                 bundle.raw_coulomb_corr_occ_alpha, state.raw_coulomb_by_occ_alpha,
                 state.fit_by_occ_alpha);
  build_corr_occ(bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b, bundle.raw_coulomb_corr_occ_beta,
                 state.raw_coulomb_by_occ_beta, state.fit_by_occ_beta);

  // Build and MO-transform each F12 geminal operator once for both alpha and beta.
  integrals::FittedSlater slater{};
  if (!integrals::make_fitted_slater(
          options.slater_beta, integrals::SlaterFitNormalization::negative_exponential_over_beta,
          slater)) {
    throw std::invalid_argument("failed to construct six-Gaussian Slater geminal fit");
  }
  auto build_geminal =
      [&](integrals::GeminalProduct op, std::vector<std::vector<double>>& raw_a_out,
          std::vector<std::vector<double>>& raw_b_out, std::vector<double>& metric_out) {
        auto df_op = integrals::build_f12_density_fitting_integrals(ri_system, df_aux_system, op,
                                                                    slater, slater, false);
        raw_a_out = transform_occ_ri_three_center_uhf(df_op.three_center, n_ri_ao, n_aux,
                                                      bundle.c_occ_ri_alpha, bundle.c_ri_alpha,
                                                      n_occ_a, n_ri, options.linalg_plan);
        raw_b_out = transform_occ_ri_three_center_uhf(df_op.three_center, n_ri_ao, n_aux,
                                                      bundle.c_occ_ri_beta, bundle.c_ri_beta,
                                                      n_occ_b, n_ri, options.linalg_plan);
        metric_out = std::move(df_op.metric);
      };
  if (!options.skip_f12_geminals) {
    build_geminal(integrals::GeminalProduct::factor, state.raw_f12_by_occ_alpha,
                  state.raw_f12_by_occ_beta, state.metric_f12);
    build_geminal(integrals::GeminalProduct::product, state.raw_f12_squared_by_occ_alpha,
                  state.raw_f12_squared_by_occ_beta, state.metric_f12_squared);
    build_geminal(integrals::GeminalProduct::factor_over_distance,
                  state.raw_f12_over_coulomb_by_occ_alpha, state.raw_f12_over_coulomb_by_occ_beta,
                  state.metric_f12_over_coulomb);
    build_geminal(integrals::GeminalProduct::gradient_product,
                  state.raw_double_commutator_by_occ_alpha, state.raw_double_commutator_by_occ_beta,
                  state.metric_double_commutator);
  }

  state.hf_energy = bundle.uhf.total_energy;
  state.n_occ_alpha = n_occ_a;
  state.n_occ_beta = n_occ_b;
  state.n_vir_alpha = n_vir_a;
  state.n_vir_beta = n_vir_b;
  state.n_mo_obs = n_mo_obs;
  state.n_cabs = n_cabs;
  state.n_ri = n_ri;
  state.n_aux = n_aux;
  state.n_aux_jk = n_aux_jk;
  state.n_obs_ao = n_obs_ao;
  state.scf_iterations = bundle.uhf.iterations;
  state.homo_energy = bundle.uhf.homo_energy;
  state.lumo_energy = bundle.uhf.lumo_energy;
  state.homo_energy_alpha = bundle.uhf.homo_energy_alpha;
  state.homo_energy_beta = bundle.uhf.homo_energy_beta;
  state.has_spin_resolved_homo = bundle.uhf.has_spin_resolved_homo;
  state.s_squared = bundle.uhf.s_squared;
  state.spin_contamination = bundle.uhf.spin_contamination;
  state.stability_restarts = bundle.uhf.stability_restarts;
  state.internal_stability = bundle.uhf.internal_stability;
  state.orbital_energies_obs_alpha = bundle.uhf.eps_alpha;
  state.orbital_energies_obs_beta = bundle.uhf.eps_beta;
  state.mo_coefficients_obs_alpha = bundle.uhf.mo_alpha;
  state.mo_coefficients_obs_beta = bundle.uhf.mo_beta;
  state.obs_overlap = bundle.uhf.one_e.overlap;

  if (build_obs_corr_df) {
    populate_uhf_obs_corr_df(bundle, options.linalg_plan);
  }
  if (include_derivatives) {
    bundle.obs_system = obs_system;
    bundle.ri_system = std::move(ri_system);
    bundle.jk_aux_system = jk_aux_system;
    bundle.df_aux_system = df_aux_system;
    bundle.slater = slater;
  } else {
    // Release heavy 3-center DF tensors and one-electron derivatives when forces are not needed,
    // while retaining the compact 2D RI overlap and correlation metric needed by pair-local
    // CABS+ and embedded local fitting (#3621 §2c).
    auto keep_s_ri = std::move(bundle.ri_one_e.overlap);
    bundle.ri_one_e = {};
    bundle.ri_one_e.overlap = std::move(keep_s_ri);
    bundle.df_coul_jk.three_center.clear();
    bundle.df_coul_jk.three_center.shrink_to_fit();
    bundle.df_coul_corr_storage.three_center.clear();
    bundle.df_coul_corr_storage.three_center.shrink_to_fit();
  }
  return bundle;
}

std::vector<double> compute_df_uhf_forces(const DfUhfResult& uhf, const core::System& obs_system,
                                          const core::System& jk_aux_system,
                                          const tensor::CpuLinalgPlan& plan) {
  const std::size_t nbf = uhf.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = uhf.n_mo;
  const std::size_t naux = uhf.naux;
  const std::size_t ncoord = obs_system.atoms.size() * 3;

  auto make_spin_d_w = [&](const std::vector<double>& c, const std::vector<double>& eps,
                           std::size_t n_occ_s, std::vector<double>& c_occ, std::vector<double>& d,
                           std::vector<double>& w) {
    c_occ.assign(nbf * n_occ_s, 0.0);
    d.assign(nbf_sq, 0.0);
    w.assign(nbf_sq, 0.0);
    if (n_occ_s == 0) return;
    std::vector<double> c_occ_e(nbf * n_occ_s, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        const double v = c[mu * n_mo + i];
        c_occ[mu * n_occ_s + i] = v;
        c_occ_e[mu * n_occ_s + i] = v * eps[i];
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ_e.data(), c_occ.data(), w.data(), 1.0, 0.0,
                     plan);
  };
  std::vector<double> c_occ_a, d_a, w_a, c_occ_b, d_b, w_b;
  make_spin_d_w(uhf.mo_alpha, uhf.eps_alpha, uhf.n_occ_alpha, c_occ_a, d_a, w_a);
  make_spin_d_w(uhf.mo_beta, uhf.eps_beta, uhf.n_occ_beta, c_occ_b, d_b, w_b);
  std::vector<double> d_tot(nbf_sq, 0.0), w_tot(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf_sq; ++k) {
    d_tot[k] = d_a[k] + d_b[k];
    w_tot[k] = w_a[k] + w_b[k];
  }

  std::vector<double> t_tot(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, uhf.df.three_center.data(), d_tot.data(), t_tot.data(), 1.0,
                   0.0, plan);
  std::vector<double> c_tot(naux, 0.0);
  apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_tot.data(), 1, c_tot.data(), 1.0, 0.0,
                                   plan);

  // Build exchange 3c and metric weights: -0.5 K(D_a) - 0.5 K(D_b).
  // When full-rank, assemble w_metric directly from fitted c_tot and f_oo to avoid cond(J)^2
  // rounding amplification on ill-conditioned RI metrics (#3529).
  const bool full_rank_metric =
      (uhf.metric_factor.effective_rank == naux && uhf.metric_factor.response_valid);
  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
    for (std::size_t a = 0; a < naux; ++a) {
      w_3c[mn * naux + a] = c_tot[a] * d_tot[mn];
    }
  }
  std::vector<double> bar_j_inv(naux * naux, 0.0);
  std::vector<double> w_metric(naux * naux, 0.0);
  if (full_rank_metric) {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] = -0.5 * c_tot[a] * c_tot[b];
      }
    }
  } else {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] = 0.5 * t_tot[a] * t_tot[b];
      }
    }
  }

  auto add_spin_exchange = [&](const std::vector<double>& c_occ_s, std::size_t n_occ_s) {
    if (n_occ_s == 0) return;
    const std::size_t oo = n_occ_s * n_occ_s;
    std::vector<double> m_oo(naux * oo, 0.0);
    std::vector<double> ao_slice(nbf_sq, 0.0);
    std::vector<double> half(nbf * n_occ_s, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = uhf.df.three_center[(mu * nbf + nu) * naux + a];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, ao_slice.data(), c_occ_s.data(), half.data(),
                       1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_occ_s, n_occ_s, nbf, c_occ_s.data(), half.data(),
                       m_oo.data() + a * oo, 1.0, 0.0, plan);
    }
    std::vector<double> f_oo(naux * oo, 0.0);
    apply_uhf_coulomb_metric_inverse(uhf.metric_factor, m_oo.data(), oo, f_oo.data(), 1.0, 0.0,
                                     plan);
    std::vector<double> k_slice(nbf_sq, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, n_occ_s, c_occ_s.data(), f_oo.data() + a * oo,
                       half.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, half.data(), c_occ_s.data(), k_slice.data(),
                       1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const double k_sym = 0.5 * (k_slice[mu * nbf + nu] + k_slice[nu * nbf + mu]);
          w_3c[(mu * nbf + nu) * naux + a] -= k_sym;
        }
      }
    }
    if (full_rank_metric) {
      tensor::cpu_gemm('N', 'T', naux, naux, oo, f_oo.data(), f_oo.data(), w_metric.data(), 0.5,
                       1.0, plan);
    } else {
      tensor::cpu_gemm('N', 'T', naux, naux, oo, m_oo.data(), m_oo.data(), bar_j_inv.data(), -0.5,
                       1.0, plan);
    }
  };
  add_spin_exchange(c_occ_a, uhf.n_occ_alpha);
  add_spin_exchange(c_occ_b, uhf.n_occ_beta);

  if (!full_rank_metric) {
    w_metric = uhf_coulomb_metric_inverse_pullback(uhf.df.metric, uhf.metric_factor, bar_j_inv,
                                                   uhf.metric_relative_threshold, plan);
  }
  const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
      obs_system, jk_aux_system, w_metric, w_3c);

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = uhf.one_e.nuclear_repulsion_derivative[coord] + df_grad[coord];
    const double* dh = uhf.one_e.hcore_derivative.data() + coord * nbf_sq;
    const double* ds = uhf.one_e.overlap_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += d_tot[mn] * dh[mn] - w_tot[mn] * ds[mn];
    }
    forces[coord] = -g;
  }
  return forces;
}

// Block-structured UHF CPHF vo-block Fock response operator:
// For symmetric pure-vo/ov perturbation matrices X_sigma (zeros on oo and vv),
// evaluates only the vo blocks of G_alpha(Xa, Xb) and G_beta(Xa, Xb):
//   J_vo_s(a, i) = sum_A B_vo_s[A](a, i) * (2*<B_vo_a[A], Xa> + 2*<B_vo_b[A], Xb>)
//   K_vo_s(a, i) = -sum_A [ B_vo_s[A] * (X_s^T * B_vo_s[A]) + (B_vv_s[A] * X_s) * B_oo_s[A] ]
// reducing per-GMRES-iteration work from 4*naux*n_mo^3 to naux*sum_s(v_s^2*o_s + 3*v_s*o_s^2).
struct UhfVoFockResponseWorkspace {
  std::size_t n_occ[2]{0, 0};
  std::size_t n_vir[2]{0, 0};
  std::size_t naux{0};
  std::vector<double> b_oo[2];
  std::vector<double> b_vo[2];
  std::vector<double> b_vv[2];
  mutable std::vector<double> q_aux;
  mutable std::vector<double> u_oo;
  mutable std::vector<double> w_vo;

  UhfVoFockResponseWorkspace(const DfUhfResult& uhf, std::size_t n_occ_a, std::size_t n_occ_b)
      : n_occ{n_occ_a, n_occ_b},
        n_vir{uhf.n_mo - n_occ_a, uhf.n_mo - n_occ_b},
        naux(uhf.naux),
        q_aux(naux, 0.0),
        u_oo(std::max(n_occ_a * n_occ_a, n_occ_b * n_occ_b), 0.0),
        w_vo(std::max(n_vir[0] * n_occ_a, n_vir[1] * n_occ_b), 0.0) {
    const std::size_t n_mo = uhf.n_mo;
    const std::size_t n_mo_sq = n_mo * n_mo;
    const std::vector<double>* src[2] = {&uhf.b_mo_alpha, &uhf.b_mo_beta};
    for (int s = 0; s < 2; ++s) {
      const std::size_t no = n_occ[s];
      const std::size_t nv = n_vir[s];
      b_oo[s].resize(naux * no * no);
      b_vo[s].resize(naux * nv * no);
      b_vv[s].resize(naux * nv * nv);
      for (std::size_t q = 0; q < naux; ++q) {
        const double* bq = src[s]->data() + q * n_mo_sq;
        double* oo = b_oo[s].data() + q * no * no;
        double* vo = b_vo[s].data() + q * nv * no;
        double* vv = b_vv[s].data() + q * nv * nv;
        for (std::size_t i = 0; i < no; ++i) {
          std::copy_n(bq + i * n_mo, no, oo + i * no);
        }
        for (std::size_t a = 0; a < nv; ++a) {
          const double* row = bq + (no + a) * n_mo;
          std::copy_n(row, no, vo + a * no);
          std::copy_n(row + no, nv, vv + a * nv);
        }
      }
    }
  }

  void apply(std::span<const double> x, std::span<double> y, const DfUhfResult& uhf,
             const tensor::CpuLinalgPlan& plan) const {
    const std::size_t ov[2] = {n_vir[0] * n_occ[0], n_vir[1] * n_occ[1]};
    const double* x_ptr[2] = {x.data(), x.data() + ov[0]};
    double* y_ptr[2] = {y.data(), y.data() + ov[0]};
    const std::vector<double>* eps[2] = {&uhf.eps_alpha, &uhf.eps_beta};

    // Diagonal orbital-energy gap term: (eps_a - eps_i) * x_{a,i}.
    for (int s = 0; s < 2; ++s) {
      const std::size_t no = n_occ[s];
      const std::size_t nv = n_vir[s];
      for (std::size_t a = 0; a < nv; ++a) {
        const double ea = (*eps[s])[no + a];
        for (std::size_t i = 0; i < no; ++i) {
          y_ptr[s][a * no + i] = (ea - (*eps[s])[i]) * x_ptr[s][a * no + i];
        }
      }
    }

    // Shared Coulomb response across alpha and beta.
    std::fill(q_aux.begin(), q_aux.end(), 0.0);
    for (int s = 0; s < 2; ++s) {
      if (ov[s] > 0 && naux > 0) {
        tensor::cpu_gemv('N', naux, ov[s], b_vo[s].data(), x_ptr[s], q_aux.data(), 2.0,
                         s == 0 ? 0.0 : 1.0, plan);
      }
    }
    for (int s = 0; s < 2; ++s) {
      if (ov[s] > 0 && naux > 0) {
        tensor::cpu_gemv('T', naux, ov[s], b_vo[s].data(), q_aux.data(), y_ptr[s], 1.0, 1.0, plan);
      }
    }

    // Spin-diagonal exchange response.
    for (int s = 0; s < 2; ++s) {
      const std::size_t no = n_occ[s];
      const std::size_t nv = n_vir[s];
      if (no == 0 || nv == 0) continue;
      for (std::size_t q = 0; q < naux; ++q) {
        const double* oo = b_oo[s].data() + q * no * no;
        const double* vo = b_vo[s].data() + q * nv * no;
        const double* vv = b_vv[s].data() + q * nv * nv;
        // Term 1: -B_vo * (X^T * B_vo)
        tensor::cpu_gemm('T', 'N', no, no, nv, x_ptr[s], vo, u_oo.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', nv, no, no, vo, u_oo.data(), y_ptr[s], -1.0, 1.0, plan);
        // Term 2: -(B_vv * X) * B_oo
        tensor::cpu_gemm('N', 'N', nv, no, nv, vv, x_ptr[s], w_vo.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', nv, no, no, w_vo.data(), oo, y_ptr[s], -1.0, 1.0, plan);
      }
    }
  }
};

// UHF 2-electron Fock response in canonical alpha/beta OBS MO frames:
//   G_alpha(Xa, Xb) = J(Xa + Xb) - K(Xa),  G_beta(Xa, Xb) = J(Xa + Xb) - K(Xb).
std::pair<std::vector<double>, std::vector<double>> apply_uhf_fock_response_mo(
    const DfUhfResult& uhf, const std::vector<double>& xa_mo, const std::vector<double>& xb_mo,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_mo = uhf.n_mo;
  const std::size_t n_mo_sq = n_mo * n_mo;
  const std::size_t naux = uhf.naux;
  std::vector<double> ga_mo(n_mo_sq, 0.0);
  std::vector<double> gb_mo(n_mo_sq, 0.0);
  // Shared Coulomb charge q_A = Tr(B_alpha[A] Xa) + Tr(B_beta[A] Xb).
  std::vector<double> q_aux(naux, 0.0);
  tensor::cpu_gemv('N', naux, n_mo_sq, uhf.b_mo_alpha.data(), xa_mo.data(), q_aux.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('N', naux, n_mo_sq, uhf.b_mo_beta.data(), xb_mo.data(), q_aux.data(), 1.0, 1.0,
                   plan);
  tensor::cpu_gemv('T', naux, n_mo_sq, uhf.b_mo_alpha.data(), q_aux.data(), ga_mo.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemv('T', naux, n_mo_sq, uhf.b_mo_beta.data(), q_aux.data(), gb_mo.data(), 1.0, 0.0,
                   plan);
  // Spin-diagonal exchange: -sum_A B_sigma[A] X_sigma B_sigma[A].
  std::vector<double> bp(n_mo_sq, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    const double* ba = uhf.b_mo_alpha.data() + a * n_mo_sq;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, ba, xa_mo.data(), bp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp.data(), ba, ga_mo.data(), -1.0, 1.0, plan);
    const double* bb = uhf.b_mo_beta.data() + a * n_mo_sq;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bb, xb_mo.data(), bp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp.data(), bb, gb_mo.data(), -1.0, 1.0, plan);
  }
  return {std::move(ga_mo), std::move(gb_mo)};
}

// Contract symmetric AO relaxation densities (pa_ao, pb_ao) with skeleton UHF Fock derivative:
//   Tr((Pa + Pb) dH) + Tr((Pa + Pb) dJ(Da + Db)) - Tr(Pa dK(Da)) - Tr(Pb dK(Db)).
void accumulate_uhf_skeleton_fock_gradient(const DfUhfResult& uhf, const core::System& obs_system,
                                           const core::System& jk_aux_system,
                                           const std::vector<double>& pa_ao,
                                           const std::vector<double>& pb_ao,
                                           const tensor::CpuLinalgPlan& plan,
                                           std::vector<double>& grad) {
  const std::size_t nbf = uhf.nbf;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t n_mo = uhf.n_mo;
  const std::size_t naux = uhf.naux;
  const std::size_t ncoord = grad.size();

  auto build_c_d = [&](const std::vector<double>& c, std::size_t n_occ_s,
                       std::vector<double>& c_occ, std::vector<double>& d) {
    c_occ.assign(nbf * n_occ_s, 0.0);
    d.assign(nbf_sq, 0.0);
    if (n_occ_s == 0) return;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ_s; ++i) {
        c_occ[mu * n_occ_s + i] = c[mu * n_mo + i];
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, c_occ.data(), c_occ.data(), d.data(), 1.0, 0.0,
                     plan);
  };
  std::vector<double> c_occ_a, d_a, c_occ_b, d_b;
  build_c_d(uhf.mo_alpha, uhf.n_occ_alpha, c_occ_a, d_a);
  build_c_d(uhf.mo_beta, uhf.n_occ_beta, c_occ_b, d_b);
  std::vector<double> d_tot(nbf_sq, 0.0), p_tot(nbf_sq, 0.0);
  for (std::size_t k = 0; k < nbf_sq; ++k) {
    d_tot[k] = d_a[k] + d_b[k];
    p_tot[k] = pa_ao[k] + pb_ao[k];
  }

  std::vector<double> t_d(naux, 0.0), t_p(naux, 0.0);
  tensor::cpu_gemv('T', nbf_sq, naux, uhf.df.three_center.data(), d_tot.data(), t_d.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemv('T', nbf_sq, naux, uhf.df.three_center.data(), p_tot.data(), t_p.data(), 1.0,
                   0.0, plan);
  std::vector<double> c_d(naux, 0.0), c_p(naux, 0.0);
  apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_d.data(), 1, c_d.data(), 1.0, 0.0, plan);
  apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_p.data(), 1, c_p.data(), 1.0, 0.0, plan);

  const bool full_rank_metric =
      (uhf.metric_factor.effective_rank == naux && uhf.metric_factor.response_valid);
  std::vector<double> w_3c(nbf_sq * naux, 0.0);
  for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
    for (std::size_t a = 0; a < naux; ++a) {
      w_3c[mn * naux + a] = c_d[a] * p_tot[mn] + c_p[a] * d_tot[mn];
    }
  }
  std::vector<double> bar_j_inv(naux * naux, 0.0);
  std::vector<double> w_metric(naux * naux, 0.0);
  if (full_rank_metric) {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        w_metric[a * naux + b] = -0.5 * (c_p[a] * c_d[b] + c_d[a] * c_p[b]);
      }
    }
  } else {
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t b = 0; b < naux; ++b) {
        bar_j_inv[a * naux + b] = t_p[a] * t_d[b];
      }
    }
  }

  auto add_spin_k = [&](const std::vector<double>& c_occ_s, std::size_t n_occ_s,
                        const std::vector<double>& p_ao_s) {
    if (n_occ_s == 0) return;
    std::vector<double> t_occ(naux * nbf * n_occ_s, 0.0);
    std::vector<double> ao_slice(nbf_sq, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          ao_slice[mu * nbf + nu] = uhf.df.three_center[(mu * nbf + nu) * naux + a];
        }
      }
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, ao_slice.data(), c_occ_s.data(),
                       t_occ.data() + a * nbf * n_occ_s, 1.0, 0.0, plan);
    }
    std::vector<double> f_occ(naux * nbf * n_occ_s, 0.0);
    apply_uhf_coulomb_metric_inverse(uhf.metric_factor, t_occ.data(), nbf * n_occ_s, f_occ.data(),
                                     1.0, 0.0, plan);
    std::vector<double> pf_occ(naux * nbf * n_occ_s, 0.0);
    std::vector<double> pt_occ(naux * nbf * n_occ_s, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, p_ao_s.data(), f_occ.data() + a * nbf * n_occ_s,
                       pf_occ.data() + a * nbf * n_occ_s, 1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', nbf, n_occ_s, nbf, p_ao_s.data(), t_occ.data() + a * nbf * n_occ_s,
                       pt_occ.data() + a * nbf * n_occ_s, 1.0, 0.0, plan);
    }
    std::vector<double> k_slice(nbf_sq, 0.0);
    for (std::size_t a = 0; a < naux; ++a) {
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_s, pf_occ.data() + a * nbf * n_occ_s,
                       c_occ_s.data(), k_slice.data(), 1.0, 0.0, plan);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const double k_sym = 0.5 * (k_slice[mu * nbf + nu] + k_slice[nu * nbf + mu]);
          w_3c[(mu * nbf + nu) * naux + a] -= 2.0 * k_sym;
        }
      }
    }
    if (full_rank_metric) {
      std::vector<double> f_p_occ(naux * nbf * n_occ_s, 0.0);
      apply_uhf_coulomb_metric_inverse(uhf.metric_factor, pt_occ.data(), nbf * n_occ_s,
                                       f_p_occ.data(), 1.0, 0.0, plan);
      std::vector<double> ex_w(naux * naux, 0.0);
      tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ_s, f_p_occ.data(), f_occ.data(),
                       ex_w.data(), 1.0, 0.0, plan);
      for (std::size_t a = 0; a < naux; ++a) {
        for (std::size_t b = 0; b < naux; ++b) {
          w_metric[a * naux + b] += 0.5 * (ex_w[a * naux + b] + ex_w[b * naux + a]);
        }
      }
    } else {
      tensor::cpu_gemm('N', 'T', naux, naux, nbf * n_occ_s, pt_occ.data(), t_occ.data(),
                       bar_j_inv.data(), -1.0, 1.0, plan);
    }
  };
  add_spin_k(c_occ_a, uhf.n_occ_alpha, pa_ao);
  add_spin_k(c_occ_b, uhf.n_occ_beta, pb_ao);

  if (!full_rank_metric) {
    w_metric = uhf_coulomb_metric_inverse_pullback(uhf.df.metric, uhf.metric_factor, bar_j_inv,
                                                   uhf.metric_relative_threshold, plan);
  }
  const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
      obs_system, jk_aux_system, w_metric, w_3c);

  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    double g = df_grad[coord];
    const double* dh = uhf.one_e.hcore_derivative.data() + coord * nbf_sq;
    for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
      g += p_tot[mn] * dh[mn];
    }
    grad[coord] += g;
  }
}

std::vector<double> pullback_uhf_ri_cotangents_to_forces(const FullMolecularUhfF12Bundle& bundle,
                                                         const MolecularF12UhfRiCotangents& cot,
                                                         const tensor::CpuLinalgPlan& plan,
                                                         std::size_t& work_acc) {
  const auto& st = bundle.state;
  const std::size_t n_occ_a = st.n_occ_alpha;
  const std::size_t n_occ_b = st.n_occ_beta;
  const std::size_t n_vir_a = st.n_vir_alpha;
  const std::size_t n_vir_b = st.n_vir_beta;
  const std::size_t n_cabs = st.n_cabs;
  const std::size_t n_ri = st.n_ri;
  const std::size_t n_ri_sq = n_ri * n_ri;
  const std::size_t n_aux = st.n_aux;
  const std::size_t n_aux_jk = st.n_aux_jk;
  const std::size_t n_obs_ao = bundle.n_obs_ao;
  const std::size_t n_cabs_ao = bundle.n_cabs_ao;
  const std::size_t n_ri_ao = bundle.n_ri_ao;
  const std::size_t n_ri_ao_sq = n_ri_ao * n_ri_ao;
  const std::size_t n_mo_obs = bundle.n_mo_obs;
  const std::size_t ncoord = bundle.ncoord;

  const bool use_compensated = bundle.state.used_inverse_cholesky_whitening;
  ScopedUhfLinalgPlan scoped_plan(plan, use_compensated);
  namespace fit_aot = generativeqc::f12::coulomb_fit_aot;

  auto any_nonzero = [](const std::vector<double>& v) {
    return std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; });
  };

  // Step 1: Pull back UHF extended DF Fock & exchange (exact VJP of F_s = H_s + J(Da+Db) - K(Ds)).
  std::vector<double> bar_hcore_a = cot.bar_fock_alpha;
  std::vector<double> bar_hcore_b = cot.bar_fock_beta;
  std::vector<double> bar_fit_jk_a(n_aux_jk * n_occ_a * n_ri, 0.0);
  std::vector<double> bar_fit_jk_b(n_aux_jk * n_occ_b * n_ri, 0.0);
  std::vector<double> bar_raw_jk_all_a(n_aux_jk * n_ri_sq, 0.0);
  std::vector<double> bar_raw_jk_all_b(n_aux_jk * n_ri_sq, 0.0);

  std::vector<double> bar_q(n_aux_jk, 0.0);
  tensor::cpu_gemv('N', n_aux_jk, n_ri_sq, st.raw_coulomb_all_alpha.data(),
                   cot.bar_fock_alpha.data(), bar_q.data(), 1.0, 0.0, plan);
  tensor::cpu_gemv('N', n_aux_jk, n_ri_sq, st.raw_coulomb_all_beta.data(), cot.bar_fock_beta.data(),
                   bar_q.data(), 1.0, 1.0, plan);
  for (std::size_t a = 0; a < n_aux_jk; ++a) {
    const double qa = bundle.jk_total_charge[a];
    const double bqa = bar_q[a];
    double* dst_a = bar_raw_jk_all_a.data() + a * n_ri_sq;
    double* dst_b = bar_raw_jk_all_b.data() + a * n_ri_sq;
    for (std::size_t k = 0; k < n_ri_sq; ++k) {
      dst_a[k] += qa * cot.bar_fock_alpha[k];
      dst_b[k] += qa * cot.bar_fock_beta[k];
    }
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      bar_fit_jk_a[(a * n_occ_a + i) * n_ri + i] += bqa;
    }
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      bar_fit_jk_b[(a * n_occ_b + i) * n_ri + i] += bqa;
    }
  }

  auto pullback_spin_exchange =
      [&](const std::vector<double>& bar_f, const std::vector<double>& bar_ex,
          const std::vector<double>& raw_occ, const std::vector<double>& fit_occ,
          std::size_t n_occ_s, std::vector<double>& bar_fit_out,
          std::vector<double>& bar_raw_all_out) {
        if (n_occ_s == 0) return;
        std::vector<double> bar_k(n_ri_sq, 0.0);
        for (std::size_t k = 0; k < n_ri_sq; ++k) {
          bar_k[k] = bar_ex[k] - bar_f[k];
        }
        const std::size_t ao_dim = n_aux_jk * n_occ_s;
        tensor::cpu_gemm('N', 'T', ao_dim, n_ri, n_ri, raw_occ.data(), bar_k.data(),
                         bar_fit_out.data(), 1.0, 1.0, plan);
        std::vector<double> bar_raw_occ(ao_dim * n_ri, 0.0);
        tensor::cpu_gemm('N', 'N', ao_dim, n_ri, n_ri, fit_occ.data(), bar_k.data(),
                         bar_raw_occ.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_aux_jk; ++a) {
          for (std::size_t i = 0; i < n_occ_s; ++i) {
            double* dst = bar_raw_all_out.data() + (a * n_ri + i) * n_ri;
            const double* src = bar_raw_occ.data() + (a * n_occ_s + i) * n_ri;
            for (std::size_t q = 0; q < n_ri; ++q) {
              dst[q] += src[q];
            }
          }
        }
      };
  pullback_spin_exchange(cot.bar_fock_alpha, cot.bar_exchange_alpha,
                         bundle.raw_coulomb_jk_occ_alpha, st.fit_occ_alpha, n_occ_a, bar_fit_jk_a,
                         bar_raw_jk_all_a);
  pullback_spin_exchange(cot.bar_fock_beta, cot.bar_exchange_beta, bundle.raw_coulomb_jk_occ_beta,
                         st.fit_occ_beta, n_occ_b, bar_fit_jk_b, bar_raw_jk_all_b);

  // Step 2: Pull back JK and correlation Coulomb fits (cutoff-aware metric response).
  auto pullback_coulomb_fit_spin = [&](const integrals::DensityFittingIntegralData& df_coul,
                                       const integrals::DensityFittingMetricFactor& metric_factor,
                                       const std::vector<double>& bar_fit,
                                       const std::vector<double>& raw_coul, std::size_t n_a,
                                       std::size_t n_occ_s, std::vector<double>& bar_metric_acc,
                                       std::vector<double>& bar_raw_acc,
                                       bool scatter_into_full_ri) {
    if (n_occ_s == 0 || !any_nonzero(bar_fit)) return;
    const std::size_t pairs = n_occ_s * n_ri;
    std::vector<double> fit_arena(fit_aot::coulomb_fit_response_arena_elements(n_a, pairs), 0.0);
    fit_aot::coulomb_fit_response_Inputs cf_in{};
    cf_in.fit_bar = bar_fit.data();
    cf_in.metric_whitener = metric_factor.inverse_square_root.data();
    cf_in.three_center = raw_coul.data();
    const auto cf_out = fit_aot::run_coulomb_fit_response_cpu(n_a, pairs, cf_in, fit_arena.data(),
                                                              fit_arena.size(), &dispatch_uhf_gemm);
    work_acc += fit_aot::coulomb_fit_response_contraction_work(n_a, pairs);
    if (metric_factor.effective_rank < n_a) {
      std::vector<double> j_inv(n_a * n_a, 0.0);
      tensor::cpu_gemm('T', 'N', n_a, n_a, n_a, metric_factor.inverse_square_root.data(),
                       metric_factor.inverse_square_root.data(), j_inv.data(), 1.0, 0.0, plan);
      std::vector<double> bar_j_inv(n_a * n_a, 0.0);
      tensor::cpu_gemm('N', 'T', n_a, n_a, pairs, bar_fit.data(), raw_coul.data(), bar_j_inv.data(),
                       1.0, 0.0, plan);
      const auto dm = integrals::density_fitting_metric_response(
          df_coul.metric, j_inv, bar_j_inv, n_a, bundle.metric_relative_threshold,
          tensor::SymmetricMatrixFunction::pseudoinverse);
      for (std::size_t k = 0; k < bar_metric_acc.size(); ++k) bar_metric_acc[k] += dm[k];
    } else {
      for (std::size_t k = 0; k < bar_metric_acc.size(); ++k) {
        bar_metric_acc[k] += cf_out.metric_bar[k];
      }
    }
    if (scatter_into_full_ri) {
      for (std::size_t a = 0; a < n_a; ++a) {
        for (std::size_t i = 0; i < n_occ_s; ++i) {
          double* dst = bar_raw_acc.data() + (a * n_ri + i) * n_ri;
          const double* src = cf_out.three_center_bar + (a * n_occ_s + i) * n_ri;
          for (std::size_t q = 0; q < n_ri; ++q) dst[q] += src[q];
        }
      }
    } else {
      for (std::size_t k = 0; k < bar_raw_acc.size(); ++k) {
        bar_raw_acc[k] += cf_out.three_center_bar[k];
      }
    }
  };

  std::vector<double> bar_metric_jk(n_aux_jk * n_aux_jk, 0.0);
  pullback_coulomb_fit_spin(bundle.df_coul_jk, bundle.coul_metric_jk, bar_fit_jk_a,
                            bundle.raw_coulomb_jk_occ_alpha, n_aux_jk, n_occ_a, bar_metric_jk,
                            bar_raw_jk_all_a, true);
  pullback_coulomb_fit_spin(bundle.df_coul_jk, bundle.coul_metric_jk, bar_fit_jk_b,
                            bundle.raw_coulomb_jk_occ_beta, n_aux_jk, n_occ_b, bar_metric_jk,
                            bar_raw_jk_all_b, true);

  std::vector<double> bar_raw_coul_corr_a = cot.bar_raw_coul_corr_alpha;
  std::vector<double> bar_raw_coul_corr_b = cot.bar_raw_coul_corr_beta;
  std::vector<double> bar_metric_corr(n_aux * n_aux, 0.0);
  pullback_coulomb_fit_spin(bundle.df_coul_corr(), bundle.coul_metric_corr(),
                            cot.bar_fit_corr_alpha, bundle.raw_coulomb_corr_occ_alpha, n_aux,
                            n_occ_a, bar_metric_corr, bar_raw_coul_corr_a, false);
  pullback_coulomb_fit_spin(bundle.df_coul_corr(), bundle.coul_metric_corr(), cot.bar_fit_corr_beta,
                            bundle.raw_coulomb_corr_occ_beta, n_aux, n_occ_b, bar_metric_corr,
                            bar_raw_coul_corr_b, false);

  // Step 3: Pull back MO integral cotangents to AO nuclear derivatives and bar_c_ri_{alpha,beta}.
  std::vector<double> grad(ncoord, 0.0);
  std::vector<double> bar_c_ri_a(n_ri_ao * n_ri, 0.0);
  std::vector<double> bar_c_ri_b(n_ri_ao * n_ri, 0.0);

  // 3a. H_core_ri_{alpha,beta} = C_ri_s^T H_ao C_ri_s.
  auto pullback_hcore_spin = [&](const std::vector<double>& bar_h, const std::vector<double>& c_ri,
                                 std::vector<double>& bar_c_ri_out) {
    if (!any_nonzero(bar_h)) return;
    std::vector<double> bar_sym(n_ri_sq, 0.0);
    for (std::size_t p = 0; p < n_ri; ++p) {
      for (std::size_t q = 0; q < n_ri; ++q) {
        bar_sym[p * n_ri + q] = bar_h[p * n_ri + q] + bar_h[q * n_ri + p];
      }
    }
    std::vector<double> h_c(n_ri_ao * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.hcore.data(), c_ri.data(),
                     h_c.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, h_c.data(), bar_sym.data(), bar_c_ri_out.data(),
                     1.0, 1.0, plan);
    std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
    std::vector<double> bar_h_ao(n_ri_ao_sq, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, c_ri.data(), bar_h.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp.data(), c_ri.data(), bar_h_ao.data(),
                     1.0, 0.0, plan);
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* dh = bundle.ri_one_e.hcore_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < n_ri_ao_sq; ++k) acc += bar_h_ao[k] * dh[k];
      grad[coord] += acc;
    }
  };
  pullback_hcore_spin(bar_hcore_a, bundle.c_ri_alpha, bar_c_ri_a);
  pullback_hcore_spin(bar_hcore_b, bundle.c_ri_beta, bar_c_ri_b);

  // 3a'. Cross-overlap S_ab = C_ri_alpha^T S_ri C_ri_beta pullback.
  if (any_nonzero(cot.bar_cross_overlap)) {
    std::vector<double> sc_b(n_ri_ao * n_ri, 0.0);
    std::vector<double> sc_a(n_ri_ao * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.overlap.data(),
                     bundle.c_ri_beta.data(), sc_b.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri, n_ri, sc_b.data(), cot.bar_cross_overlap.data(),
                     bar_c_ri_a.data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, bundle.ri_one_e.overlap.data(),
                     bundle.c_ri_alpha.data(), sc_a.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, sc_a.data(), cot.bar_cross_overlap.data(),
                     bar_c_ri_b.data(), 1.0, 1.0, plan);
    std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
    std::vector<double> bar_s_ao(n_ri_ao_sq, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, bundle.c_ri_alpha.data(),
                     cot.bar_cross_overlap.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp.data(), bundle.c_ri_beta.data(),
                     bar_s_ao.data(), 1.0, 0.0, plan);
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < n_ri_ao_sq; ++k) acc += bar_s_ao[k] * ds[k];
      grad[coord] += acc;
    }
  }

  // 3b. Full-RI JK Coulomb pullback (sum alpha + beta weights into one AO 3-center weight array).
  if (any_nonzero(bar_metric_jk) || any_nonzero(bar_raw_jk_all_a) ||
      any_nonzero(bar_raw_jk_all_b)) {
    std::vector<double> bar_3c_ao(n_ri_ao_sq * n_aux_jk, 0.0);
    auto accum_full_ri_spin = [&](const std::vector<double>& bar_raw_all,
                                  const std::vector<double>& c_ri,
                                  std::vector<double>& bar_c_ri_out) {
      if (!any_nonzero(bar_raw_all)) return;
      std::vector<double> ao_slice(n_ri_ao_sq, 0.0);
      std::vector<double> ao_c(n_ri_ao * n_ri, 0.0);
      std::vector<double> bar_sym(n_ri_sq, 0.0);
      std::vector<double> tmp(n_ri_ao * n_ri, 0.0);
      std::vector<double> bar_ao_slice(n_ri_ao_sq, 0.0);
      for (std::size_t a = 0; a < n_aux_jk; ++a) {
        const double* bm = bar_raw_all.data() + a * n_ri_sq;
        for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
            ao_slice[mu * n_ri_ao + nu] =
                bundle.df_coul_jk.three_center[(mu * n_ri_ao + nu) * n_aux_jk + a];
          }
        }
        for (std::size_t p = 0; p < n_ri; ++p) {
          for (std::size_t q = 0; q < n_ri; ++q) {
            bar_sym[p * n_ri + q] = bm[p * n_ri + q] + bm[q * n_ri + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), c_ri.data(),
                         ao_c.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, ao_c.data(), bar_sym.data(),
                         bar_c_ri_out.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri, c_ri.data(), bm, tmp.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp.data(), c_ri.data(),
                         bar_ao_slice.data(), 1.0, 0.0, plan);
        for (std::size_t mn = 0; mn < n_ri_ao_sq; ++mn) {
          bar_3c_ao[mn * n_aux_jk + a] += bar_ao_slice[mn];
        }
      }
    };
    accum_full_ri_spin(bar_raw_jk_all_a, bundle.c_ri_alpha, bar_c_ri_a);
    accum_full_ri_spin(bar_raw_jk_all_b, bundle.c_ri_beta, bar_c_ri_b);
    const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
        bundle.ri_system, bundle.jk_aux_system, bar_metric_jk, bar_3c_ao);
    for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += df_grad[coord];
  }

  // Helper to accumulate occupied-left 3c pullback for one spin into bar_c_ri and bar_3c_ao.
  auto accum_occ_3c_spin =
      [&](const std::vector<double>& bar_t_occ, const std::vector<double>& ao_three_center,
          const std::vector<double>& c_occ_ri, const std::vector<double>& c_ri, std::size_t n_occ_s,
          std::vector<double>& bar_c_ri_out, std::vector<double>& bar_3c_ao_acc) {
        if (n_occ_s == 0 || !any_nonzero(bar_t_occ)) return;
        std::vector<double> ao_slice(n_ri_ao_sq, 0.0);
        std::vector<double> ao_c_ri(n_ri_ao * n_ri, 0.0);
        std::vector<double> ao_c_occ(n_ri_ao * n_occ_s, 0.0);
        std::vector<double> bar_c_occ_add(n_ri_ao * n_occ_s, 0.0);
        std::vector<double> tmp_occ_ao(n_ri_ao * n_ri, 0.0);
        std::vector<double> bar_ao_slice(n_ri_ao_sq, 0.0);
        for (std::size_t a = 0; a < n_aux; ++a) {
          const double* bt = bar_t_occ.data() + a * n_occ_s * n_ri;
          for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
            for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
              ao_slice[mu * n_ri_ao + nu] = ao_three_center[(mu * n_ri_ao + nu) * n_aux + a];
            }
          }
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_ri_ao, ao_slice.data(), c_ri.data(),
                           ao_c_ri.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_ri_ao, n_occ_s, n_ri, ao_c_ri.data(), bt,
                           bar_c_occ_add.data(), 1.0, 0.0, plan);
          for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
            for (std::size_t i = 0; i < n_occ_s; ++i) {
              bar_c_ri_out[mu * n_ri + i] += bar_c_occ_add[mu * n_occ_s + i];
            }
          }
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_occ_s, n_ri_ao, ao_slice.data(), c_occ_ri.data(),
                           ao_c_occ.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_occ_s, ao_c_occ.data(), bt,
                           bar_c_ri_out.data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'N', n_ri_ao, n_ri, n_occ_s, c_occ_ri.data(), bt, tmp_occ_ao.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri, tmp_occ_ao.data(), c_ri.data(),
                           bar_ao_slice.data(), 1.0, 0.0, plan);
          for (std::size_t mn = 0; mn < n_ri_ao_sq; ++mn) {
            bar_3c_ao_acc[mn * n_aux + a] += bar_ao_slice[mn];
          }
        }
      };

  // 3c. Correlation Coulomb (RI occupied + optional OBS UCCSD/(T)/V_sp DF tensors).
  const std::size_t obs_mo_sq = n_mo_obs * n_mo_obs;
  auto reduce_obs_corr_spin = [&](const std::vector<double>& bar_b,
                                  const std::vector<double>& bar_fit,
                                  const std::vector<double>& bar_raw,
                                  const std::vector<double>& raw_obs_ref,
                                  const std::vector<double>& b_obs_ref,
                                  const std::vector<double>& fit_obs_ref) {
    std::vector<double> total_bar_raw;
    const bool hb = !bar_b.empty() && any_nonzero(bar_b);
    const bool hf = !bar_fit.empty() && any_nonzero(bar_fit);
    const bool hr = !bar_raw.empty() && any_nonzero(bar_raw);
    if (!hb && !hf && !hr) return total_bar_raw;
    if (raw_obs_ref.size() != n_aux * obs_mo_sq) {
      throw std::logic_error("UHF OBS correlation DF pullback requested without OBS DF tensors");
    }
    total_bar_raw.assign(n_aux * obs_mo_sq, 0.0);
    if (hr) {
      for (std::size_t k = 0; k < total_bar_raw.size(); ++k) total_bar_raw[k] += bar_raw[k];
    }
    const auto& metric_corr = bundle.coul_metric_corr();
    if (hb) {
      tensor::cpu_gemm('T', 'N', n_aux, obs_mo_sq, n_aux, metric_corr.inverse_square_root.data(),
                       bar_b.data(), total_bar_raw.data(), 1.0, 1.0, plan);
      std::vector<double> dm;
      if (metric_corr.used_inverse_cholesky) {
        std::vector<double> m_mat(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_b.data(), b_obs_ref.data(),
                         m_mat.data(), 1.0, 0.0, plan);
        dm = uhf_coulomb_metric_cholesky_gram_pullback(metric_corr, m_mat, plan);
      } else {
        std::vector<double> bar_w(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_b.data(), raw_obs_ref.data(),
                         bar_w.data(), 1.0, 0.0, plan);
        dm = uhf_coulomb_metric_whitener_pullback(bundle.df_coul_corr().metric, metric_corr, bar_w,
                                                  bundle.metric_relative_threshold, plan);
      }
      for (std::size_t k = 0; k < bar_metric_corr.size(); ++k) bar_metric_corr[k] += dm[k];
    }
    if (hf) {
      if (metric_corr.effective_rank == n_aux && metric_corr.response_valid) {
        std::vector<double> bar_raw_fit(n_aux * obs_mo_sq, 0.0);
        apply_uhf_coulomb_metric_inverse(metric_corr, bar_fit.data(), obs_mo_sq, bar_raw_fit.data(),
                                         1.0, 0.0, plan);
        for (std::size_t k = 0; k < total_bar_raw.size(); ++k) {
          total_bar_raw[k] += bar_raw_fit[k];
        }
        std::vector<double> w_fit(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_raw_fit.data(), fit_obs_ref.data(),
                         w_fit.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_aux; ++a) {
          for (std::size_t b = 0; b < n_aux; ++b) {
            bar_metric_corr[a * n_aux + b] -= 0.5 * (w_fit[a * n_aux + b] + w_fit[b * n_aux + a]);
          }
        }
      } else {
        apply_uhf_coulomb_metric_inverse(metric_corr, bar_fit.data(), obs_mo_sq,
                                         total_bar_raw.data(), 1.0, 1.0, plan);
        std::vector<double> bar_j_inv(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, obs_mo_sq, bar_fit.data(), raw_obs_ref.data(),
                         bar_j_inv.data(), 1.0, 0.0, plan);
        const auto dm =
            uhf_coulomb_metric_inverse_pullback(bundle.df_coul_corr().metric, metric_corr,
                                                bar_j_inv, bundle.metric_relative_threshold, plan);
        for (std::size_t k = 0; k < bar_metric_corr.size(); ++k) bar_metric_corr[k] += dm[k];
      }
    }
    return total_bar_raw;
  };
  const auto bar_raw_obs_a = reduce_obs_corr_spin(
      cot.bar_b_mo_corr_alpha, cot.bar_fit_coul_obs_alpha, cot.bar_raw_coul_obs_alpha,
      bundle.raw_coul_obs_alpha, bundle.b_mo_corr_alpha, bundle.fit_coul_obs_alpha);
  const auto bar_raw_obs_b = reduce_obs_corr_spin(
      cot.bar_b_mo_corr_beta, cot.bar_fit_coul_obs_beta, cot.bar_raw_coul_obs_beta,
      bundle.raw_coul_obs_beta, bundle.b_mo_corr_beta, bundle.fit_coul_obs_beta);

  if (!cot.bar_metric_corr_extra.empty()) {
    if (cot.bar_metric_corr_extra.size() != n_aux * n_aux) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_metric_corr_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
      bar_metric_corr[k] += cot.bar_metric_corr_extra[k];
    }
  }

  if (any_nonzero(bar_metric_corr) || any_nonzero(bar_raw_coul_corr_a) ||
      any_nonzero(bar_raw_coul_corr_b) || !bar_raw_obs_a.empty() || !bar_raw_obs_b.empty()) {
    std::vector<double> bar_3c_ao(n_ri_ao_sq * n_aux, 0.0);
    accum_occ_3c_spin(bar_raw_coul_corr_a, bundle.df_coul_corr().three_center,
                      bundle.c_occ_ri_alpha, bundle.c_ri_alpha, n_occ_a, bar_c_ri_a, bar_3c_ao);
    accum_occ_3c_spin(bar_raw_coul_corr_b, bundle.df_coul_corr().three_center, bundle.c_occ_ri_beta,
                      bundle.c_ri_beta, n_occ_b, bar_c_ri_b, bar_3c_ao);
    auto accum_obs_3c_spin = [&](const std::vector<double>& bar_raw_obs,
                                 const std::vector<double>& c_obs,
                                 std::vector<double>& bar_c_ri_out) {
      if (bar_raw_obs.empty()) return;
      std::vector<double> ao_obs(n_obs_ao * n_obs_ao, 0.0);
      std::vector<double> ao_c(n_obs_ao * n_mo_obs, 0.0);
      std::vector<double> bar_sym(obs_mo_sq, 0.0);
      std::vector<double> bar_c_add(n_obs_ao * n_mo_obs, 0.0);
      std::vector<double> tmp_mo_ao(n_obs_ao * n_mo_obs, 0.0);
      std::vector<double> bar_ao_obs(n_obs_ao * n_obs_ao, 0.0);
      const auto& ao_3c = bundle.df_coul_corr().three_center;
      for (std::size_t a = 0; a < n_aux; ++a) {
        const double* bm = bar_raw_obs.data() + a * obs_mo_sq;
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
            ao_obs[mu * n_obs_ao + nu] = ao_3c[(mu * n_ri_ao + nu) * n_aux + a];
          }
        }
        for (std::size_t p = 0; p < n_mo_obs; ++p) {
          for (std::size_t q = 0; q < n_mo_obs; ++q) {
            bar_sym[p * n_mo_obs + q] = bm[p * n_mo_obs + q] + bm[q * n_mo_obs + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_obs_ao, ao_obs.data(), c_obs.data(),
                         ao_c.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, ao_c.data(), bar_sym.data(),
                         bar_c_add.data(), 1.0, 0.0, plan);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          for (std::size_t p = 0; p < n_mo_obs; ++p) {
            bar_c_ri_out[mu * n_ri + p] += bar_c_add[mu * n_mo_obs + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, c_obs.data(), bm, tmp_mo_ao.data(),
                         1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_mo_obs, tmp_mo_ao.data(), c_obs.data(),
                         bar_ao_obs.data(), 1.0, 0.0, plan);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
            bar_3c_ao[(mu * n_ri_ao + nu) * n_aux + a] += bar_ao_obs[mu * n_obs_ao + nu];
          }
        }
      }
    };
    accum_obs_3c_spin(bar_raw_obs_a, bundle.uhf.mo_alpha, bar_c_ri_a);
    accum_obs_3c_spin(bar_raw_obs_b, bundle.uhf.mo_beta, bar_c_ri_b);
    const auto df_grad = integrals::contract_weighted_density_fitting_derivative(
        bundle.ri_system, bundle.df_aux_system, bar_metric_corr, bar_3c_ao);
    for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += df_grad[coord];
  }

  // 3d. F12 geminal operators (one at a time, summing alpha and beta AO 3c weights).
  auto pullback_geminal = [&](integrals::GeminalProduct op, const std::vector<double>& bar_a,
                              const std::vector<double>& bar_b,
                              const std::vector<double>& bar_metric) {
    const bool has_3c = any_nonzero(bar_a) || any_nonzero(bar_b);
    const bool has_metric = any_nonzero(bar_metric);
    if (!has_3c && !has_metric) return;
    std::vector<double> bar_3c_ao;
    if (has_3c) {
      bar_3c_ao.assign(n_ri_ao_sq * n_aux, 0.0);
      auto df_val = integrals::build_f12_density_fitting_integrals(
          bundle.ri_system, bundle.df_aux_system, op, bundle.slater, bundle.slater, false);
      accum_occ_3c_spin(bar_a, df_val.three_center, bundle.c_occ_ri_alpha, bundle.c_ri_alpha,
                        n_occ_a, bar_c_ri_a, bar_3c_ao);
      accum_occ_3c_spin(bar_b, df_val.three_center, bundle.c_occ_ri_beta, bundle.c_ri_beta, n_occ_b,
                        bar_c_ri_b, bar_3c_ao);
    }
    const auto df_grad = integrals::contract_weighted_f12_density_fitting_derivative(
        bundle.ri_system, bundle.df_aux_system, op, bundle.slater, bundle.slater,
        has_metric ? std::span<const double>(bar_metric) : std::span<const double>{},
        has_3c ? std::span<const double>(bar_3c_ao) : std::span<const double>{});
    for (std::size_t coord = 0; coord < ncoord; ++coord) grad[coord] += df_grad[coord];
  };
  pullback_geminal(integrals::GeminalProduct::factor, cot.bar_raw_f12_alpha, cot.bar_raw_f12_beta,
                   cot.bar_metric_f12);
  pullback_geminal(integrals::GeminalProduct::product, cot.bar_raw_f12_sq_alpha,
                   cot.bar_raw_f12_sq_beta, cot.bar_metric_f12_sq);
  pullback_geminal(integrals::GeminalProduct::factor_over_distance, cot.bar_raw_f12_over_r_alpha,
                   cot.bar_raw_f12_over_r_beta, cot.bar_metric_f12_over_r);
  pullback_geminal(integrals::GeminalProduct::gradient_product, cot.bar_raw_comm_alpha,
                   cot.bar_raw_comm_beta, cot.bar_metric_comm);

  if (!cot.bar_c_ri_alpha_extra.empty()) {
    if (cot.bar_c_ri_alpha_extra.size() != n_ri_ao * n_ri) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_ri_alpha_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_ri_ao * n_ri; ++k) bar_c_ri_a[k] += cot.bar_c_ri_alpha_extra[k];
  }
  if (!cot.bar_c_ri_beta_extra.empty()) {
    if (cot.bar_c_ri_beta_extra.size() != n_ri_ao * n_ri) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_ri_beta_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_ri_ao * n_ri; ++k) bar_c_ri_b[k] += cot.bar_c_ri_beta_extra[k];
  }
  if (!cot.bar_s_ri_ao_extra.empty()) {
    if (cot.bar_s_ri_ao_extra.size() != n_ri_ao_sq) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_s_ri_ao_extra has unexpected size");
    }
    for (std::size_t coord = 0; coord < ncoord; ++coord) {
      const double* ds = bundle.ri_one_e.overlap_derivative.data() + coord * n_ri_ao_sq;
      double acc = 0.0;
      for (std::size_t k = 0; k < n_ri_ao_sq; ++k) acc += cot.bar_s_ri_ao_extra[k] * ds[k];
      grad[coord] += acc;
    }
  }

  // Step 4: Shared CABS+ frame pullback (combining CABS column cotangents from alpha and beta).
  std::vector<double> bar_c_obs_a(n_obs_ao * n_mo_obs, 0.0);
  std::vector<double> bar_c_obs_b(n_obs_ao * n_mo_obs, 0.0);
  std::vector<double> bar_c_top(n_obs_ao * n_cabs, 0.0);
  std::vector<double> bar_v(n_cabs_ao * n_cabs, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      bar_c_obs_a[mu * n_mo_obs + p] = bar_c_ri_a[mu * n_ri + p];
      bar_c_obs_b[mu * n_mo_obs + p] = bar_c_ri_b[mu * n_ri + p];
    }
    for (std::size_t c = 0; c < n_cabs; ++c) {
      bar_c_top[mu * n_cabs + c] =
          bar_c_ri_a[mu * n_ri + (n_mo_obs + c)] + bar_c_ri_b[mu * n_ri + (n_mo_obs + c)];
    }
  }
  for (std::size_t mu = 0; mu < n_cabs_ao; ++mu) {
    for (std::size_t c = 0; c < n_cabs; ++c) {
      bar_v[mu * n_cabs + c] = bar_c_ri_a[(n_obs_ao + mu) * n_ri + (n_mo_obs + c)] +
                               bar_c_ri_b[(n_obs_ao + mu) * n_ri + (n_mo_obs + c)];
    }
  }

  // Pull back C_cabs_top = -C_alpha * (M * V), M = C_alpha^T S_ox, S_perp = S_xx - M^T M.
  if (n_cabs > 0) {
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_mo_obs, n_cabs, bar_c_top.data(), bundle.mv.data(),
                     bar_c_obs_a.data(), -1.0, 1.0, plan);
    std::vector<double> bar_mv(n_mo_obs * n_cabs, 0.0);
    tensor::cpu_gemm('T', 'N', n_mo_obs, n_cabs, n_obs_ao, bundle.uhf.mo_alpha.data(),
                     bar_c_top.data(), bar_mv.data(), -1.0, 0.0, plan);
    std::vector<double> bar_m(n_mo_obs * n_cabs_ao, 0.0);
    tensor::cpu_gemm('N', 'T', n_mo_obs, n_cabs_ao, n_cabs, bar_mv.data(), bundle.v_cabs.data(),
                     bar_m.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_cabs_ao, n_cabs, n_mo_obs, bundle.m_proj.data(), bar_mv.data(),
                     bar_v.data(), 1.0, 1.0, plan);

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
          coeff =
              (g_cabs[p * n_cabs + static_cast<std::size_t>(sq_idx)] / std::sqrt(lq)) / (lq - lp);
        } else if (sp_idx >= 0) {
          coeff =
              (g_cabs[q * n_cabs + static_cast<std::size_t>(sp_idx)] / std::sqrt(lp)) / (lp - lq);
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

    tensor::cpu_gemm('N', 'N', n_mo_obs, n_cabs_ao, n_cabs_ao, bundle.m_proj.data(),
                     bar_s_perp.data(), bar_m.data(), -2.0, 1.0, plan);
    std::vector<double> bar_s_ox(n_obs_ao * n_cabs_ao, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_cabs_ao, n_mo_obs, bundle.uhf.mo_alpha.data(),
                     bar_m.data(), bar_s_ox.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_mo_obs, n_cabs_ao, bundle.s_ox.data(), bar_m.data(),
                     bar_c_obs_a.data(), 1.0, 1.0, plan);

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

  if (!cot.bar_c_obs_alpha_extra.empty()) {
    if (cot.bar_c_obs_alpha_extra.size() != n_obs_ao * n_mo_obs) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_obs_alpha_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_obs_ao * n_mo_obs; ++k) {
      bar_c_obs_a[k] += cot.bar_c_obs_alpha_extra[k];
    }
  }
  if (!cot.bar_c_obs_beta_extra.empty()) {
    if (cot.bar_c_obs_beta_extra.size() != n_obs_ao * n_mo_obs) {
      throw std::invalid_argument(
          "MolecularF12UhfRiCotangents::bar_c_obs_beta_extra has unexpected size");
    }
    for (std::size_t k = 0; k < n_obs_ao * n_mo_obs; ++k) {
      bar_c_obs_b[k] += cot.bar_c_obs_beta_extra[k];
    }
  }

  // Step 5: Exact coupled DF-UHF canonical orbital & CPHF Z-vector pullback.
  std::vector<double> la(n_mo_obs * n_mo_obs, 0.0);
  std::vector<double> lb(n_mo_obs * n_mo_obs, 0.0);
  tensor::cpu_gemm('T', 'N', n_mo_obs, n_mo_obs, n_obs_ao, bundle.uhf.mo_alpha.data(),
                   bar_c_obs_a.data(), la.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo_obs, n_mo_obs, n_obs_ao, bundle.uhf.mo_beta.data(),
                   bar_c_obs_b.data(), lb.data(), 1.0, 0.0, plan);

  std::vector<double> pa_mo(n_mo_obs * n_mo_obs, 0.0);
  std::vector<double> pb_mo(n_mo_obs * n_mo_obs, 0.0);
  auto fill_canonical = [&](const std::vector<double>& lmat, const std::vector<double>& eps,
                            std::size_t begin, std::size_t end, std::vector<double>& pmat) {
    for (std::size_t p = begin; p < end; ++p) {
      for (std::size_t q = p + 1; q < end; ++q) {
        const double anti = lmat[p * n_mo_obs + q] - lmat[q * n_mo_obs + p];
        if (std::abs(anti) > 1.0e-13) {
          const double denom = eps[q] - eps[p];
          if (std::abs(denom) <= 1.0e-10) {
            throw std::runtime_error(
                "near-degenerate UHF canonical orbitals with nonzero non-invariant F12 gradient");
          }
          const double val = 0.5 * anti / denom;
          pmat[p * n_mo_obs + q] = val;
          pmat[q * n_mo_obs + p] = val;
        }
      }
    }
  };
  fill_canonical(la, bundle.uhf.eps_alpha, 0, n_occ_a, pa_mo);
  fill_canonical(la, bundle.uhf.eps_alpha, n_occ_a, n_mo_obs, pa_mo);
  fill_canonical(lb, bundle.uhf.eps_beta, 0, n_occ_b, pb_mo);
  fill_canonical(lb, bundle.uhf.eps_beta, n_occ_b, n_mo_obs, pb_mo);

  const auto [ga_rot, gb_rot] = apply_uhf_fock_response_mo(bundle.uhf, pa_mo, pb_mo, plan);
  const std::size_t ov_a = n_vir_a * n_occ_a;
  const std::size_t ov_b = n_vir_b * n_occ_b;
  const std::size_t ov_tot = ov_a + ov_b;
  std::vector<double> rhs_vo(ov_tot, 0.0);
  std::vector<double> diag_precond(ov_tot, 0.0);
  for (std::size_t a = 0; a < n_vir_a; ++a) {
    const std::size_t pa = n_occ_a + a;
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      rhs_vo[a * n_occ_a + i] =
          (la[pa * n_mo_obs + i] - la[i * n_mo_obs + pa]) + 2.0 * ga_rot[pa * n_mo_obs + i];
      const double gap = bundle.uhf.eps_alpha[pa] - bundle.uhf.eps_alpha[i];
      diag_precond[a * n_occ_a + i] = std::max(std::abs(gap), 1.0e-2);
    }
  }
  for (std::size_t a = 0; a < n_vir_b; ++a) {
    const std::size_t pa = n_occ_b + a;
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      rhs_vo[ov_a + a * n_occ_b + i] =
          (lb[pa * n_mo_obs + i] - lb[i * n_mo_obs + pa]) + 2.0 * gb_rot[pa * n_mo_obs + i];
      const double gap = bundle.uhf.eps_beta[pa] - bundle.uhf.eps_beta[i];
      diag_precond[ov_a + a * n_occ_b + i] = std::max(std::abs(gap), 1.0e-2);
    }
  }

  // Solve coupled UHF CPHF A_UHF Z = rhs_vo using preconditioned GMRES (handles both SPD and
  // small-gap / near-instability UHF orbital Hessians reliably).
  std::vector<double> z_vo(ov_tot, 0.0);
  if (ov_tot > 0 && any_nonzero(rhs_vo)) {
    const UhfVoFockResponseWorkspace vo_ws(bundle.uhf, n_occ_a, n_occ_b);
    const response::LinearResponseProblem cphf_problem(
        ov_tot, [&](std::span<const double> x, std::span<double> y) {
          vo_ws.apply(x, y, bundle.uhf, plan);
        });
    const auto cphf_res =
        detail::solve_symmetric_cphf_host(cphf_problem, diag_precond, rhs_vo, 0, true);
    if (!cphf_res.converged) {
      throw std::runtime_error(std::string("open-shell DF-UHF CPHF failed to converge: ") +
                               response::gmres_status_name(cphf_res.gmres_status));
    }
    z_vo.assign(cphf_res.solution.begin(), cphf_res.solution.end());
  }

  for (std::size_t a = 0; a < n_vir_a; ++a) {
    const std::size_t pa = n_occ_a + a;
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      const double v = -0.5 * z_vo[a * n_occ_a + i];
      pa_mo[pa * n_mo_obs + i] = v;
      pa_mo[i * n_mo_obs + pa] = v;
    }
  }
  for (std::size_t a = 0; a < n_vir_b; ++a) {
    const std::size_t pa = n_occ_b + a;
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      const double v = -0.5 * z_vo[ov_a + a * n_occ_b + i];
      pb_mo[pa * n_mo_obs + i] = v;
      pb_mo[i * n_mo_obs + pa] = v;
    }
  }

  const auto [ga_tot, gb_tot] = apply_uhf_fock_response_mo(bundle.uhf, pa_mo, pb_mo, plan);
  auto build_bar_s_mo = [&](const std::vector<double>& lmat, const std::vector<double>& eps,
                            const std::vector<double>& pmat, const std::vector<double>& gmat,
                            std::size_t n_occ_s) {
    std::vector<double> bar_s(n_mo_obs * n_mo_obs, 0.0);
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      for (std::size_t q = 0; q < n_mo_obs; ++q) {
        double val = -0.25 * (lmat[p * n_mo_obs + q] + lmat[q * n_mo_obs + p]) -
                     0.5 * (eps[p] + eps[q]) * pmat[p * n_mo_obs + q];
        if (p < n_occ_s && q < n_occ_s) {
          val -= gmat[p * n_mo_obs + q];
        } else if ((p < n_occ_s && q >= n_occ_s) || (p >= n_occ_s && q < n_occ_s)) {
          val -= 0.5 * gmat[p * n_mo_obs + q];
        }
        bar_s[p * n_mo_obs + q] = val;
      }
    }
    return bar_s;
  };
  const auto bar_s_a_mo = build_bar_s_mo(la, bundle.uhf.eps_alpha, pa_mo, ga_tot, n_occ_a);
  const auto bar_s_b_mo = build_bar_s_mo(lb, bundle.uhf.eps_beta, pb_mo, gb_tot, n_occ_b);

  auto mo_to_ao = [&](const std::vector<double>& c, const std::vector<double>& m_mo) {
    std::vector<double> tmp(n_obs_ao * n_mo_obs, 0.0);
    std::vector<double> out(n_obs_ao * n_obs_ao, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo_obs, n_mo_obs, c.data(), m_mo.data(), tmp.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_mo_obs, tmp.data(), c.data(), out.data(), 1.0,
                     0.0, plan);
    return out;
  };
  const auto pa_ao = mo_to_ao(bundle.uhf.mo_alpha, pa_mo);
  const auto pb_ao = mo_to_ao(bundle.uhf.mo_beta, pb_mo);
  const auto bar_s_a_ao = mo_to_ao(bundle.uhf.mo_alpha, bar_s_a_mo);
  const auto bar_s_b_ao = mo_to_ao(bundle.uhf.mo_beta, bar_s_b_mo);

  const std::size_t n_obs_ao_sq = n_obs_ao * n_obs_ao;
  const bool has_bar_s_obs_extra = !cot.bar_s_obs_ao_extra.empty();
  if (has_bar_s_obs_extra && cot.bar_s_obs_ao_extra.size() != n_obs_ao_sq) {
    throw std::invalid_argument(
        "MolecularF12UhfRiCotangents::bar_s_obs_ao_extra has unexpected size");
  }
  for (std::size_t coord = 0; coord < ncoord; ++coord) {
    const double* ds = bundle.uhf.one_e.overlap_derivative.data() + coord * n_obs_ao_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < n_obs_ao_sq; ++k) {
      const double extra = has_bar_s_obs_extra ? cot.bar_s_obs_ao_extra[k] : 0.0;
      acc += (bar_s_a_ao[k] + bar_s_b_ao[k] + extra) * ds[k];
    }
    grad[coord] += acc;
  }
  accumulate_uhf_skeleton_fock_gradient(bundle.uhf, bundle.obs_system, bundle.jk_aux_system, pa_ao,
                                        pb_ao, plan, grad);

  std::vector<double> forces(ncoord, 0.0);
  for (std::size_t coord = 0; coord < ncoord; ++coord) forces[coord] = -grad[coord];
  return forces;
}

}  // namespace

MolecularUhfF12ForceSession::MolecularUhfF12ForceSession(
    std::shared_ptr<detail::FullMolecularUhfF12Bundle> impl)
    : impl_(std::move(impl)) {}

MolecularUhfF12ForceSession MolecularUhfF12ForceSession::prepare(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, bool with_derivatives,
    const MolecularDfMp2F12Options& options) {
  auto bundle =
      std::make_shared<detail::FullMolecularUhfF12Bundle>(build_full_molecular_uhf_f12_bundle(
          obs_system, cabs_system, df_aux_system, with_derivatives, options, true));
  return MolecularUhfF12ForceSession(std::move(bundle));
}

const PreparedMolecularUhfF12State& MolecularUhfF12ForceSession::state() const {
  return impl_->state;
}
std::size_t MolecularUhfF12ForceSession::ncoord() const noexcept { return impl_->ncoord; }
std::size_t MolecularUhfF12ForceSession::n_ri_ao() const noexcept { return impl_->n_ri_ao; }
std::size_t MolecularUhfF12ForceSession::n_cabs_ao() const noexcept { return impl_->n_cabs_ao; }
const std::vector<double>& MolecularUhfF12ForceSession::c_ri_alpha() const {
  return impl_->c_ri_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::c_ri_beta() const {
  return impl_->c_ri_beta;
}
const std::vector<double>& MolecularUhfF12ForceSession::s_ri() const {
  return impl_->ri_one_e.overlap;
}
const std::vector<double>& MolecularUhfF12ForceSession::corr_coulomb_metric() const {
  return impl_->df_coul_corr().metric;
}
const std::vector<double>& MolecularUhfF12ForceSession::corr_coulomb_metric_whitener() const {
  return impl_->coul_metric_corr().inverse_square_root;
}
std::size_t MolecularUhfF12ForceSession::corr_coulomb_metric_rank() const noexcept {
  return impl_->coul_metric_corr().effective_rank;
}
const std::vector<double>& MolecularUhfF12ForceSession::raw_coul_obs_alpha() const {
  return impl_->raw_coul_obs_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::b_mo_corr_alpha() const {
  return impl_->b_mo_corr_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::fit_coul_obs_alpha() const {
  return impl_->fit_coul_obs_alpha;
}
const std::vector<double>& MolecularUhfF12ForceSession::raw_coul_obs_beta() const {
  return impl_->raw_coul_obs_beta;
}
const std::vector<double>& MolecularUhfF12ForceSession::b_mo_corr_beta() const {
  return impl_->b_mo_corr_beta;
}
const std::vector<double>& MolecularUhfF12ForceSession::fit_coul_obs_beta() const {
  return impl_->fit_coul_obs_beta;
}
std::vector<double> MolecularUhfF12ForceSession::hf_forces() const {
  if (!impl_->has_derivatives) {
    throw std::logic_error(
        "MolecularUhfF12ForceSession::hf_forces requires prepare(..., with_derivatives=true)");
  }
  return compute_df_uhf_forces(impl_->uhf, impl_->obs_system, impl_->jk_aux_system,
                               impl_->linalg_plan);
}
std::vector<double> MolecularUhfF12ForceSession::pullback_forces(
    const MolecularF12UhfRiCotangents& cot, std::size_t& work_acc) const {
  if (!impl_->has_derivatives) {
    throw std::logic_error(
        "MolecularUhfF12ForceSession::pullback_forces requires prepare(..., "
        "with_derivatives=true)");
  }
  return pullback_uhf_ri_cotangents_to_forces(*impl_, cot, impl_->linalg_plan, work_acc);
}

namespace detail {

MolecularDfMp2F12Result compute_molecular_df_mp2_f12_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfMp2F12Options& options) {
  const auto bundle = build_full_molecular_uhf_f12_bundle(obs_system, cabs_system, df_aux_system,
                                                          options.compute_forces, options, false);
  const auto& st = bundle.state;
  const std::size_t na = st.n_occ_alpha;
  const std::size_t nb = st.n_occ_beta;
  const std::size_t va = st.n_vir_alpha;
  const std::size_t vb = st.n_vir_beta;
  const std::size_t n_mo_obs = st.n_mo_obs;
  const std::size_t n_cabs = st.n_cabs;
  const std::size_t n_ri = st.n_ri;
  const std::size_t n_aux = st.n_aux;

  const bool use_compensated = st.used_inverse_cholesky_whitening;
  ScopedUhfLinalgPlan scoped_plan(options.linalg_plan, use_compensated);
  std::size_t total_work = 0;

  // 1. Separate alpha and beta CABS singles (each is 0.5x the spin-adapted restricted functional).
  double cabs_energy = 0.0;
  double cabs_max_res = 0.0;
  std::optional<MolecularF12UhfRiCotangents> cabs_cot_opt;
  if (options.compute_forces) {
    cabs_cot_opt.emplace(na, nb, n_ri, n_aux);
  }
  if (na > 0) {
    const auto ca = solve_cabs_singles_cpu(na, n_ri, st.fock_ri_alpha, options.compute_forces,
                                           options.linalg_plan);
    cabs_energy += 0.5 * ca.energy;
    total_work += ca.contraction_work;
    for (double r : ca.residual) (void)core::update_finite_max_abs(cabs_max_res, r);
    if (options.compute_forces) {
      for (std::size_t k = 0; k < ca.bar_fock.size(); ++k) {
        cabs_cot_opt->bar_fock_alpha[k] += 0.5 * ca.bar_fock[k];
      }
    }
  }
  if (nb > 0) {
    const auto cb = solve_cabs_singles_cpu(nb, n_ri, st.fock_ri_beta, options.compute_forces,
                                           options.linalg_plan);
    cabs_energy += 0.5 * cb.energy;
    total_work += cb.contraction_work;
    for (double r : cb.residual) (void)core::update_finite_max_abs(cabs_max_res, r);
    if (options.compute_forces) {
      for (std::size_t k = 0; k < cb.bar_fock.size(); ++k) {
        cabs_cot_opt->bar_fock_beta[k] += 0.5 * cb.bar_fock[k];
      }
    }
  }

  // 2. Spin-resolved MP2-F12/3C(FIX) via build-time AOT same-spin and opposite-spin kernels.
  namespace ss_aot = generativeqc::f12::same_spin_generated;
  namespace os_aot = generativeqc::f12::opp_spin_generated;

  std::optional<MolecularF12UhfRiCotangents> mp2_cot_opt;
  std::optional<MolecularF12UhfRiCotangents> f12_cot_opt;
  if (options.compute_forces) {
    mp2_cot_opt.emplace(na, nb, n_ri, n_aux);
    f12_cot_opt.emplace(na, nb, n_ri, n_aux);
  }

  auto add_occ_slice = [&](std::vector<double>& dst_all, std::size_t n_occ_s, std::size_t idx,
                           const double* src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* dst = dst_all.data() + (a * n_occ_s + idx) * n_ri;
      const double* s = src + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) dst[p] += s[p];
    }
  };
  auto add_vec = [](std::vector<double>& dst, const double* src) {
    for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
  };

  double mp2_energy = 0.0;
  double f12_energy = 0.0;
  const double one = 1.0;
  const double zero = 0.0;

  // Resolve active occupied indices per spin channel; frozen core orbitals stay in HF,
  // extended Fock, CABS singles, and the strong-orthogonality projector Q_12 (#3588).
  const auto& frozen_b = options.frozen_occupied_indices_beta.empty()
                             ? options.frozen_occupied_indices
                             : options.frozen_occupied_indices_beta;
  const auto occ_space_a = resolve_molecular_occupied_space_cpu(
      obs_system, st.obs_overlap, st.mo_coefficients_obs_alpha, st.orbital_energies_obs_alpha, na,
      options.n_frozen_core, options.frozen_occupied_indices, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_uhf_cpu(alpha)", /*allow_empty=*/true,
      "alpha");
  const auto occ_space_b = resolve_molecular_occupied_space_cpu(
      obs_system, st.obs_overlap, st.mo_coefficients_obs_beta, st.orbital_energies_obs_beta, nb,
      options.n_frozen_core, frozen_b, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh,
      options.linalg_plan, "compute_molecular_df_mp2_f12_uhf_cpu(beta)", /*allow_empty=*/true,
      "beta");
  const auto& active_occ_a = occ_space_a.active_indices;
  const auto& active_occ_b = occ_space_b.active_indices;
  if (active_occ_a.empty() && active_occ_b.empty()) {
    throw std::invalid_argument(
        "compute_molecular_df_mp2_f12_uhf_cpu: frozen-core selection leaves zero active occupied "
        "orbitals");
  }
  validate_frozen_core_orbital_gap(na, active_occ_a, st.fock_ri_alpha, n_ri,
                                   "compute_molecular_df_mp2_f12_uhf_cpu(alpha)");
  validate_frozen_core_orbital_gap(nb, active_occ_b, st.fock_ri_beta, n_ri,
                                   "compute_molecular_df_mp2_f12_uhf_cpu(beta)");

  // 2a. Same-spin triplet pairs (alpha-alpha and beta-beta, i < j over active occupied).
  auto eval_same_spin_sector = [&](std::size_t n_occ_s, std::size_t n_vir_s,
                                   const std::vector<std::size_t>& active_s,
                                   const std::vector<double>& fock_s,
                                   const std::vector<double>& ex_s,
                                   const std::vector<std::vector<double>>& fit_s,
                                   const std::vector<std::vector<double>>& raw_coul_s,
                                   const std::vector<std::vector<double>>& raw_f12_s,
                                   const std::vector<std::vector<double>>& raw_f12_sq_s,
                                   const std::vector<std::vector<double>>& raw_fg_s,
                                   const std::vector<std::vector<double>>& raw_uf_s,
                                   bool is_alpha) {
    if (active_s.size() < 2) return;
    std::size_t arena_sz =
        ss_aot::mp2_f12_same_spin_arena_elements(n_occ_s, n_vir_s, n_cabs, n_aux);
    if (options.compute_forces) {
      arena_sz = std::max(
          arena_sz, ss_aot::mp2_f12_same_spin_vjp_arena_elements(n_occ_s, n_vir_s, n_cabs, n_aux));
    }
    std::vector<double> arena(arena_sz, 0.0);
    std::vector<double> sel_i(n_occ_s, 0.0);
    std::vector<double> sel_j(n_occ_s, 0.0);

    for (std::size_t ia = 0; ia < active_s.size(); ++ia) {
      const std::size_t i = active_s[ia];
      std::fill(sel_i.begin(), sel_i.end(), 0.0);
      sel_i[i] = 1.0;
      for (std::size_t ja = ia + 1; ja < active_s.size(); ++ja) {
        const std::size_t j = active_s[ja];
        std::fill(sel_j.begin(), sel_j.end(), 0.0);
        sel_j[j] = 1.0;

        ss_aot::mp2_f12_same_spin_Inputs in{};
        in.exchange = ex_s.data();
        in.fit_i = fit_s[i].data();
        in.fit_j = fit_s[j].data();
        in.fock = fock_s.data();
        in.metric_double_commutator = st.metric_double_commutator.data();
        in.metric_f12 = st.metric_f12.data();
        in.metric_f12_over_coulomb = st.metric_f12_over_coulomb.data();
        in.metric_f12_squared = st.metric_f12_squared.data();
        in.raw_coulomb_j = raw_coul_s[j].data();
        in.raw_double_commutator_i = raw_uf_s[i].data();
        in.raw_double_commutator_j = raw_uf_s[j].data();
        in.raw_f12_i = raw_f12_s[i].data();
        in.raw_f12_j = raw_f12_s[j].data();
        in.raw_f12_over_coulomb_i = raw_fg_s[i].data();
        in.raw_f12_over_coulomb_j = raw_fg_s[j].data();
        in.raw_f12_squared_i = raw_f12_sq_s[i].data();
        in.raw_f12_squared_j = raw_f12_sq_s[j].data();
        in.select_i = sel_i.data();
        in.select_j = sel_j.data();

        const auto out = ss_aot::run_mp2_f12_same_spin_cpu(
            n_occ_s, n_vir_s, n_cabs, n_aux, in, arena.data(), arena.size(), &dispatch_uhf_gemm);
        mp2_energy += out.ordinary_pair_energy[0];
        f12_energy += out.pair_energy[0];
        total_work += ss_aot::mp2_f12_same_spin_contraction_work(n_occ_s, n_vir_s, n_cabs, n_aux);

        if (options.compute_forces) {
          auto run_ss_vjp = [&](const double* b_ord, const double* b_f12,
                                MolecularF12UhfRiCotangents& cot) {
            ss_aot::mp2_f12_same_spin_vjp_Inputs vin{};
            vin.bar_ordinary_pair_energy = b_ord;
            vin.bar_pair_energy = b_f12;
            vin.exchange = in.exchange;
            vin.fit_i = in.fit_i;
            vin.fit_j = in.fit_j;
            vin.fock = in.fock;
            vin.metric_double_commutator = in.metric_double_commutator;
            vin.metric_f12 = in.metric_f12;
            vin.metric_f12_over_coulomb = in.metric_f12_over_coulomb;
            vin.metric_f12_squared = in.metric_f12_squared;
            vin.raw_coulomb_j = in.raw_coulomb_j;
            vin.raw_double_commutator_i = in.raw_double_commutator_i;
            vin.raw_double_commutator_j = in.raw_double_commutator_j;
            vin.raw_f12_i = in.raw_f12_i;
            vin.raw_f12_j = in.raw_f12_j;
            vin.raw_f12_over_coulomb_i = in.raw_f12_over_coulomb_i;
            vin.raw_f12_over_coulomb_j = in.raw_f12_over_coulomb_j;
            vin.raw_f12_squared_i = in.raw_f12_squared_i;
            vin.raw_f12_squared_j = in.raw_f12_squared_j;
            vin.select_i = in.select_i;
            vin.select_j = in.select_j;
            const auto vo = ss_aot::run_mp2_f12_same_spin_vjp_cpu(n_occ_s, n_vir_s, n_cabs, n_aux,
                                                                  vin, arena.data(), arena.size(),
                                                                  &dispatch_uhf_gemm);
            total_work +=
                ss_aot::mp2_f12_same_spin_vjp_contraction_work(n_occ_s, n_vir_s, n_cabs, n_aux);
            if (is_alpha) {
              add_vec(cot.bar_fock_alpha, vo.bar_fock);
              add_vec(cot.bar_exchange_alpha, vo.bar_exchange);
              add_occ_slice(cot.bar_fit_corr_alpha, n_occ_s, i, vo.bar_fit_i);
              add_occ_slice(cot.bar_fit_corr_alpha, n_occ_s, j, vo.bar_fit_j);
              add_occ_slice(cot.bar_raw_coul_corr_alpha, n_occ_s, j, vo.bar_raw_coulomb_j);
              add_occ_slice(cot.bar_raw_f12_alpha, n_occ_s, i, vo.bar_raw_f12_i);
              add_occ_slice(cot.bar_raw_f12_alpha, n_occ_s, j, vo.bar_raw_f12_j);
              add_occ_slice(cot.bar_raw_f12_sq_alpha, n_occ_s, i, vo.bar_raw_f12_squared_i);
              add_occ_slice(cot.bar_raw_f12_sq_alpha, n_occ_s, j, vo.bar_raw_f12_squared_j);
              add_occ_slice(cot.bar_raw_f12_over_r_alpha, n_occ_s, i,
                            vo.bar_raw_f12_over_coulomb_i);
              add_occ_slice(cot.bar_raw_f12_over_r_alpha, n_occ_s, j,
                            vo.bar_raw_f12_over_coulomb_j);
              add_occ_slice(cot.bar_raw_comm_alpha, n_occ_s, i, vo.bar_raw_double_commutator_i);
              add_occ_slice(cot.bar_raw_comm_alpha, n_occ_s, j, vo.bar_raw_double_commutator_j);
            } else {
              add_vec(cot.bar_fock_beta, vo.bar_fock);
              add_vec(cot.bar_exchange_beta, vo.bar_exchange);
              add_occ_slice(cot.bar_fit_corr_beta, n_occ_s, i, vo.bar_fit_i);
              add_occ_slice(cot.bar_fit_corr_beta, n_occ_s, j, vo.bar_fit_j);
              add_occ_slice(cot.bar_raw_coul_corr_beta, n_occ_s, j, vo.bar_raw_coulomb_j);
              add_occ_slice(cot.bar_raw_f12_beta, n_occ_s, i, vo.bar_raw_f12_i);
              add_occ_slice(cot.bar_raw_f12_beta, n_occ_s, j, vo.bar_raw_f12_j);
              add_occ_slice(cot.bar_raw_f12_sq_beta, n_occ_s, i, vo.bar_raw_f12_squared_i);
              add_occ_slice(cot.bar_raw_f12_sq_beta, n_occ_s, j, vo.bar_raw_f12_squared_j);
              add_occ_slice(cot.bar_raw_f12_over_r_beta, n_occ_s, i, vo.bar_raw_f12_over_coulomb_i);
              add_occ_slice(cot.bar_raw_f12_over_r_beta, n_occ_s, j, vo.bar_raw_f12_over_coulomb_j);
              add_occ_slice(cot.bar_raw_comm_beta, n_occ_s, i, vo.bar_raw_double_commutator_i);
              add_occ_slice(cot.bar_raw_comm_beta, n_occ_s, j, vo.bar_raw_double_commutator_j);
            }
            add_vec(cot.bar_metric_f12, vo.bar_metric_f12);
            add_vec(cot.bar_metric_f12_sq, vo.bar_metric_f12_squared);
            add_vec(cot.bar_metric_f12_over_r, vo.bar_metric_f12_over_coulomb);
            add_vec(cot.bar_metric_comm, vo.bar_metric_double_commutator);
          };
          run_ss_vjp(&one, &zero, *mp2_cot_opt);
          run_ss_vjp(&zero, &one, *f12_cot_opt);
        }
      }
    }
  };
  eval_same_spin_sector(na, va, active_occ_a, st.fock_ri_alpha, st.exchange_ri_alpha,
                        st.fit_by_occ_alpha, st.raw_coulomb_by_occ_alpha, st.raw_f12_by_occ_alpha,
                        st.raw_f12_squared_by_occ_alpha, st.raw_f12_over_coulomb_by_occ_alpha,
                        st.raw_double_commutator_by_occ_alpha, true);
  eval_same_spin_sector(nb, vb, active_occ_b, st.fock_ri_beta, st.exchange_ri_beta,
                        st.fit_by_occ_beta, st.raw_coulomb_by_occ_beta, st.raw_f12_by_occ_beta,
                        st.raw_f12_squared_by_occ_beta, st.raw_f12_over_coulomb_by_occ_beta,
                        st.raw_double_commutator_by_occ_beta, false);

  // 2b. Opposite-spin alpha-beta pairs over active occupied orbitals.
  if (!active_occ_a.empty() && !active_occ_b.empty()) {
    std::size_t arena_sz = os_aot::mp2_f12_opp_spin_arena_elements(na, nb, n_mo_obs, n_ri, n_aux);
    if (options.compute_forces) {
      arena_sz = std::max(
          arena_sz, os_aot::mp2_f12_opp_spin_vjp_arena_elements(na, nb, n_mo_obs, n_ri, n_aux));
    }
    std::vector<double> arena(arena_sz, 0.0);
    std::vector<double> sel_i(n_ri, 0.0);
    std::vector<double> sel_j(n_ri, 0.0);

    for (std::size_t i : active_occ_a) {
      std::fill(sel_i.begin(), sel_i.end(), 0.0);
      sel_i[i] = 1.0;
      for (std::size_t j : active_occ_b) {
        std::fill(sel_j.begin(), sel_j.end(), 0.0);
        sel_j[j] = 1.0;

        os_aot::mp2_f12_opp_spin_Inputs in{};
        in.cross_overlap = st.cross_overlap_ri.data();
        in.exchange_alpha = st.exchange_ri_alpha.data();
        in.exchange_beta = st.exchange_ri_beta.data();
        in.fit_i_alpha = st.fit_by_occ_alpha[i].data();
        in.fit_j_beta = st.fit_by_occ_beta[j].data();
        in.fock_alpha = st.fock_ri_alpha.data();
        in.fock_beta = st.fock_ri_beta.data();
        in.metric_double_commutator = st.metric_double_commutator.data();
        in.metric_geminal = st.metric_f12.data();
        in.metric_geminal_coulomb = st.metric_f12_over_coulomb.data();
        in.metric_squared_geminal = st.metric_f12_squared.data();
        in.raw_coulomb_j_beta = st.raw_coulomb_by_occ_beta[j].data();
        in.raw_double_commutator_i_alpha = st.raw_double_commutator_by_occ_alpha[i].data();
        in.raw_double_commutator_j_beta = st.raw_double_commutator_by_occ_beta[j].data();
        in.raw_geminal_coulomb_i_alpha = st.raw_f12_over_coulomb_by_occ_alpha[i].data();
        in.raw_geminal_coulomb_j_beta = st.raw_f12_over_coulomb_by_occ_beta[j].data();
        in.raw_geminal_i_alpha = st.raw_f12_by_occ_alpha[i].data();
        in.raw_geminal_j_beta = st.raw_f12_by_occ_beta[j].data();
        in.raw_squared_geminal_i_alpha = st.raw_f12_squared_by_occ_alpha[i].data();
        in.raw_squared_geminal_j_beta = st.raw_f12_squared_by_occ_beta[j].data();
        in.select_i = sel_i.data();
        in.select_j = sel_j.data();

        const auto out = os_aot::run_mp2_f12_opp_spin_cpu(
            na, nb, n_mo_obs, n_ri, n_aux, in, arena.data(), arena.size(), &dispatch_uhf_gemm);
        mp2_energy += out.ordinary_pair_energy[0];
        f12_energy += out.pair_energy[0];
        total_work += os_aot::mp2_f12_opp_spin_contraction_work(na, nb, n_mo_obs, n_ri, n_aux);

        if (options.compute_forces) {
          auto run_os_vjp = [&](const double* b_ord, const double* b_f12,
                                MolecularF12UhfRiCotangents& cot) {
            os_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
            vin.bar_ordinary_pair_energy = b_ord;
            vin.bar_pair_energy = b_f12;
            vin.cross_overlap = in.cross_overlap;
            vin.exchange_alpha = in.exchange_alpha;
            vin.exchange_beta = in.exchange_beta;
            vin.fit_i_alpha = in.fit_i_alpha;
            vin.fit_j_beta = in.fit_j_beta;
            vin.fock_alpha = in.fock_alpha;
            vin.fock_beta = in.fock_beta;
            vin.metric_double_commutator = in.metric_double_commutator;
            vin.metric_geminal = in.metric_geminal;
            vin.metric_geminal_coulomb = in.metric_geminal_coulomb;
            vin.metric_squared_geminal = in.metric_squared_geminal;
            vin.raw_coulomb_j_beta = in.raw_coulomb_j_beta;
            vin.raw_double_commutator_i_alpha = in.raw_double_commutator_i_alpha;
            vin.raw_double_commutator_j_beta = in.raw_double_commutator_j_beta;
            vin.raw_geminal_coulomb_i_alpha = in.raw_geminal_coulomb_i_alpha;
            vin.raw_geminal_coulomb_j_beta = in.raw_geminal_coulomb_j_beta;
            vin.raw_geminal_i_alpha = in.raw_geminal_i_alpha;
            vin.raw_geminal_j_beta = in.raw_geminal_j_beta;
            vin.raw_squared_geminal_i_alpha = in.raw_squared_geminal_i_alpha;
            vin.raw_squared_geminal_j_beta = in.raw_squared_geminal_j_beta;
            vin.select_i = in.select_i;
            vin.select_j = in.select_j;
            const auto vo = os_aot::run_mp2_f12_opp_spin_vjp_cpu(
                na, nb, n_mo_obs, n_ri, n_aux, vin, arena.data(), arena.size(), &dispatch_uhf_gemm);
            total_work +=
                os_aot::mp2_f12_opp_spin_vjp_contraction_work(na, nb, n_mo_obs, n_ri, n_aux);

            add_vec(cot.bar_cross_overlap, vo.bar_cross_overlap);
            add_vec(cot.bar_fock_alpha, vo.bar_fock_alpha);
            add_vec(cot.bar_fock_beta, vo.bar_fock_beta);
            add_vec(cot.bar_exchange_alpha, vo.bar_exchange_alpha);
            add_vec(cot.bar_exchange_beta, vo.bar_exchange_beta);
            add_occ_slice(cot.bar_fit_corr_alpha, na, i, vo.bar_fit_i_alpha);
            add_occ_slice(cot.bar_fit_corr_beta, nb, j, vo.bar_fit_j_beta);
            add_occ_slice(cot.bar_raw_coul_corr_beta, nb, j, vo.bar_raw_coulomb_j_beta);
            add_occ_slice(cot.bar_raw_f12_alpha, na, i, vo.bar_raw_geminal_i_alpha);
            add_occ_slice(cot.bar_raw_f12_beta, nb, j, vo.bar_raw_geminal_j_beta);
            add_occ_slice(cot.bar_raw_f12_sq_alpha, na, i, vo.bar_raw_squared_geminal_i_alpha);
            add_occ_slice(cot.bar_raw_f12_sq_beta, nb, j, vo.bar_raw_squared_geminal_j_beta);
            add_occ_slice(cot.bar_raw_f12_over_r_alpha, na, i, vo.bar_raw_geminal_coulomb_i_alpha);
            add_occ_slice(cot.bar_raw_f12_over_r_beta, nb, j, vo.bar_raw_geminal_coulomb_j_beta);
            add_occ_slice(cot.bar_raw_comm_alpha, na, i, vo.bar_raw_double_commutator_i_alpha);
            add_occ_slice(cot.bar_raw_comm_beta, nb, j, vo.bar_raw_double_commutator_j_beta);
            add_vec(cot.bar_metric_f12, vo.bar_metric_geminal);
            add_vec(cot.bar_metric_f12_sq, vo.bar_metric_squared_geminal);
            add_vec(cot.bar_metric_f12_over_r, vo.bar_metric_geminal_coulomb);
            add_vec(cot.bar_metric_comm, vo.bar_metric_double_commutator);
          };
          run_os_vjp(&one, &zero, *mp2_cot_opt);
          run_os_vjp(&zero, &one, *f12_cot_opt);
        }
      }
    }
  }

  MolecularDfMp2F12Result result;
  result.is_unrestricted = true;
  result.hf_energy = st.hf_energy;
  result.cabs_singles_energy = cabs_energy;
  result.mp2_ordinary_energy = mp2_energy;
  result.f12_correction_energy = f12_energy;
  result.total_energy = result.hf_energy + result.cabs_singles_energy + result.mp2_ordinary_energy +
                        result.f12_correction_energy;
  result.n_occ = na;
  result.n_vir = va;
  result.n_occ_alpha = na;
  result.n_occ_beta = nb;
  result.n_vir_alpha = va;
  result.n_vir_beta = vb;
  result.n_cabs = n_cabs;
  result.n_aux = n_aux;
  result.n_aux_jk = st.n_aux_jk;
  result.n_obs_ao = st.n_obs_ao;
  result.n_frozen_core = occ_space_a.frozen_indices.size();
  result.frozen_occupied_indices = occ_space_a.frozen_indices;
  result.frozen_occupied_indices_beta = occ_space_b.frozen_indices;
  if (occ_space_a.has_boundary_shell_gap && occ_space_b.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh =
        std::min(occ_space_a.boundary_shell_gap_eh, occ_space_b.boundary_shell_gap_eh);
  } else if (occ_space_a.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh = occ_space_a.boundary_shell_gap_eh;
  } else if (occ_space_b.has_boundary_shell_gap) {
    result.has_boundary_shell_gap = true;
    result.boundary_shell_gap_eh = occ_space_b.boundary_shell_gap_eh;
  }
  result.scf_iterations = st.scf_iterations;
  result.cabs_max_residual = cabs_max_res;
  result.orbital_energies_obs = st.orbital_energies_obs_alpha;
  result.homo_energy = st.homo_energy;
  result.lumo_energy = st.lumo_energy;
  result.homo_energy_alpha = st.homo_energy_alpha;
  result.homo_energy_beta = st.homo_energy_beta;
  result.has_spin_resolved_homo = st.has_spin_resolved_homo;
  result.s_squared = st.s_squared;
  result.spin_contamination = st.spin_contamination;
  result.stability_restarts = st.stability_restarts;
  result.internal_stability = st.internal_stability;
  result.mo_coefficients_obs = st.mo_coefficients_obs_alpha;
  result.mo_coefficients_obs_beta = st.mo_coefficients_obs_beta;
  result.obs_overlap = st.obs_overlap;

  if (options.compute_forces) {
    result.hf_forces = compute_df_uhf_forces(bundle.uhf, bundle.obs_system, bundle.jk_aux_system,
                                             options.linalg_plan);
    result.cabs_singles_forces = pullback_uhf_ri_cotangents_to_forces(
        bundle, *cabs_cot_opt, options.linalg_plan, total_work);
    result.mp2_ordinary_forces =
        pullback_uhf_ri_cotangents_to_forces(bundle, *mp2_cot_opt, options.linalg_plan, total_work);
    result.f12_correction_forces =
        pullback_uhf_ri_cotangents_to_forces(bundle, *f12_cot_opt, options.linalg_plan, total_work);
    result.total_forces.assign(bundle.ncoord, 0.0);
    for (std::size_t c = 0; c < bundle.ncoord; ++c) {
      result.total_forces[c] = result.hf_forces[c] + result.cabs_singles_forces[c] +
                               result.mp2_ordinary_forces[c] + result.f12_correction_forces[c];
    }
  }
  result.contraction_work = total_work;
  return result;
}

}  // namespace detail
}  // namespace generativeqc::f12
