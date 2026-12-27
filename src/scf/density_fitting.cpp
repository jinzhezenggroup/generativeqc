#include "scf/density_fitting.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "core/finite_reductions.hpp"
#include "molecule/basis.hpp"
#include "runtime/resource_usage.hpp"
#include "runtime/web_phase_profile.hpp"
#include "runtime/web_threads.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "scf/cuda_density_fitting_final_state.hpp"
#include "scf/df_exchange_policy.hpp"
#include "scf/df_projected_exchange_schedule.hpp"
#include "scf/df_streamed_k_policy.hpp"
#include "tensor/cpu_linalg.hpp"
#include "tensor/symmetric_matrix_function.hpp"

namespace generativeqc::scf {
namespace {

std::size_t index(std::size_t row, std::size_t column, std::size_t n) { return row * n + column; }

using EigenResult = tensor::CpuSymmetricEigenResult;

EigenResult symmetric_eigen(std::vector<double> matrix, std::size_t n) {
  // Current endpoint evidence keeps the metric eigensolve on the deterministic
  // scalar schedule; dense response products below may still use the external provider.
  const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::scalar,
                                   tensor::CpuLinalgThreadOwnership::task_parallel, 1};
  return tensor::cpu_symmetric_eigen(std::move(matrix), n, plan);
}

bool checked_multiply(std::size_t first, std::size_t second, std::size_t& product) {
  if (first != 0 && second > std::numeric_limits<std::size_t>::max() / first) {
    return false;
  }
  product = first * second;
  return true;
}

std::size_t checked_matrix_elements(std::size_t dimension, const char* description) {
  std::size_t elements = 0;
  if (dimension == 0 || !checked_multiply(dimension, dimension, elements)) {
    throw std::invalid_argument(description);
  }
  return elements;
}

std::size_t checked_three_center_elements(std::size_t nbf, std::size_t naux) {
  const std::size_t matrix_elements =
      checked_matrix_elements(nbf, "DF orbital dimension is invalid");
  std::size_t elements = 0;
  if (naux == 0 || !checked_multiply(matrix_elements, naux, elements)) {
    throw std::invalid_argument("DF three-center dimensions are invalid");
  }
  return elements;
}

void require_finite(const std::vector<double>& values, const char* description) {
  if (!std::all_of(values.begin(), values.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument(description);
  }
}

std::size_t three_center_index(std::size_t mu, std::size_t nu, std::size_t auxiliary,
                               std::size_t nbf, std::size_t naux) {
  return (mu * nbf + nu) * naux + auxiliary;
}

bool df_can_parallelize_with_dense_blas() noexcept {
#ifdef __EMSCRIPTEN__
  // Eigen 5.0.1 SIMD128 is stateless and reentrant across WASM pthreads.
  return true;
#else
  return !tensor::cpu_openblas_built() || tensor::cpu_openblas_local_thread_control_built();
#endif
}

tensor::CpuLinalgPlan df_dense_plan(bool in_parallel) noexcept {
  return {tensor::CpuLinalgProvider::automatic,
          in_parallel ? tensor::CpuLinalgThreadOwnership::task_parallel
                      : tensor::CpuLinalgThreadOwnership::provider_parallel,
          1};
}

// Cache-blocked transpose from pair-major [pair][Q] to auxiliary-major [Q][pair].
void transpose_pair_to_aux_major(const double* src, double* dst, std::size_t pairs,
                                 std::size_t naux) {
  constexpr std::size_t kTile = 32;
  const std::size_t pair_tiles = (pairs + kTile - 1) / kTile;
  const unsigned nthreads =
      pairs * naux >= 65536 ? runtime::web_threads::worker_count(pair_tiles) : 1U;
  runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
    const std::size_t tile_begin = (pair_tiles * tid) / active;
    const std::size_t tile_end = (pair_tiles * (tid + 1)) / active;
    for (std::size_t pt = tile_begin; pt < tile_end; ++pt) {
      const std::size_t p0 = pt * kTile;
      const std::size_t p1 = std::min(pairs, p0 + kTile);
      for (std::size_t q0 = 0; q0 < naux; q0 += kTile) {
        const std::size_t q1 = std::min(naux, q0 + kTile);
        for (std::size_t p = p0; p < p1; ++p) {
          const double* src_row = src + p * naux;
          for (std::size_t q = q0; q < q1; ++q) dst[q * pairs + p] = src_row[q];
        }
      }
    }
  });
}

void validate_three_center(const DensityFittingThreeCenter& three_center) {
  const std::size_t expected = checked_three_center_elements(three_center.nbf, three_center.naux);
  if (three_center.values.size() != expected || three_center.effective_rank == 0 ||
      three_center.effective_rank > three_center.naux ||
      (!three_center.auxiliary_major_values.empty() &&
       three_center.auxiliary_major_values.size() != expected)) {
    throw std::invalid_argument("orthonormalized DF three-center tensor is inconsistent");
  }
  if (expected >= 65536) {
    const unsigned nthreads = runtime::web_threads::worker_count(expected / 16384);
    std::atomic<bool> nonfinite{false};
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
      const std::size_t begin = (expected * tid) / active;
      const std::size_t end = (expected * (tid + 1)) / active;
      const double* data = three_center.values.data();
      for (std::size_t i = begin; i < end; ++i) {
        if (!std::isfinite(data[i])) {
          nonfinite.store(true, std::memory_order_relaxed);
          return;
        }
      }
    });
    if (nonfinite.load(std::memory_order_relaxed))
      throw std::invalid_argument("orthonormalized DF three-center entries must be finite");
  } else {
    require_finite(three_center.values, "orthonormalized DF three-center entries must be finite");
  }
  if (!three_center.auxiliary_major_values.empty()) {
    // This cache is a layout copy, not a second scientific input. Both vectors
    // are publicly mutable; finite same-sized stale caches must not change J/K.
    // Tile in 32x32 blocks so both layouts stay L1-resident during verification.
    const auto pairs = three_center.nbf * three_center.nbf;
    const auto naux = three_center.naux;
    constexpr std::size_t kTile = 32;
    const std::size_t pair_tiles = (pairs + kTile - 1) / kTile;
    const unsigned nthreads =
        expected >= 65536 ? runtime::web_threads::worker_count(pair_tiles) : 1U;
    std::atomic<bool> stale{false};
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
      const std::size_t tile_begin = (pair_tiles * tid) / active;
      const std::size_t tile_end = (pair_tiles * (tid + 1)) / active;
      const double* pair_major = three_center.values.data();
      const double* aux_major = three_center.auxiliary_major_values.data();
      for (std::size_t pt = tile_begin; pt < tile_end; ++pt) {
        if (stale.load(std::memory_order_relaxed)) return;
        const std::size_t p0 = pt * kTile;
        const std::size_t p1 = std::min(pairs, p0 + kTile);
        for (std::size_t q0 = 0; q0 < naux; q0 += kTile) {
          const std::size_t q1 = std::min(naux, q0 + kTile);
          for (std::size_t p = p0; p < p1; ++p) {
            const double* pm = pair_major + p * naux;
            for (std::size_t q = q0; q < q1; ++q) {
              if (aux_major[q * pairs + p] != pm[q]) {
                stale.store(true, std::memory_order_relaxed);
                return;
              }
            }
          }
        }
      }
    });
    if (stale.load(std::memory_order_relaxed))
      throw std::invalid_argument("orthonormalized DF provider cache is stale");
  }
}

void validate_density(const std::vector<double>& density, std::size_t matrix_elements) {
  if (density.size() != matrix_elements) {
    throw std::invalid_argument("DF density dimensions are inconsistent");
  }
  require_finite(density, "DF density entries must be finite");
}

std::vector<double> build_coulomb(const DensityFittingThreeCenter& three_center,
                                  const std::vector<double>& density) {
  const std::size_t nbf = three_center.nbf;
  const std::size_t naux = three_center.naux;
  const std::size_t pairs = nbf * nbf;
  std::vector<double> auxiliary_density(naux, 0.0);
  std::vector<double> coulomb(pairs, 0.0);

  constexpr std::size_t kDenseCoulombMinimum = 16;
  const bool use_dense = nbf >= kDenseCoulombMinimum && tensor::cpu_dense_provider_available();
  const bool can_parallel = !use_dense || df_can_parallelize_with_dense_blas();

  // Step 1: auxiliary_density[Q] = sum_{pair} B(pair, Q) * D(pair).
  if (!three_center.auxiliary_major_values.empty()) {
    const double* b_aux = three_center.auxiliary_major_values.data();
    const unsigned nthreads =
        (can_parallel && pairs * naux >= 16384) ? runtime::web_threads::worker_count(naux) : 1U;
    const auto plan = df_dense_plan(nthreads > 1U);
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
      const std::size_t q0 = (naux * tid) / active;
      const std::size_t q1 = (naux * (tid + 1)) / active;
      if (q0 >= q1) return;
      if (use_dense) {
        tensor::cpu_gemv('N', q1 - q0, pairs, b_aux + q0 * pairs, density.data(),
                         auxiliary_density.data() + q0, 1.0, 0.0, plan);
      } else {
        for (std::size_t q = q0; q < q1; ++q) {
          const double* row = b_aux + q * pairs;
          double sum = 0.0;
          for (std::size_t p = 0; p < pairs; ++p) sum += row[p] * density[p];
          auxiliary_density[q] = sum;
        }
      }
    });
  } else {
    // Contract directly from pair-major values without duplicating the full tensor.
    unsigned nthreads =
        (can_parallel && pairs * naux >= 16384) ? runtime::web_threads::worker_count(pairs) : 1U;
    std::vector<std::vector<double>> partial;
    if (nthreads > 1U) {
      try {
        partial.assign(nthreads, std::vector<double>(naux, 0.0));
      } catch (const std::bad_alloc&) {
        partial.clear();
        nthreads = 1U;
      }
    }
    const auto plan = df_dense_plan(nthreads > 1U);
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
      const std::size_t p0 = (pairs * tid) / active;
      const std::size_t p1 = (pairs * (tid + 1)) / active;
      if (p0 >= p1) return;
      double* target = active > 1U ? partial[tid].data() : auxiliary_density.data();
      if (use_dense) {
        tensor::cpu_gemv('T', p1 - p0, naux, three_center.values.data() + p0 * naux,
                         density.data() + p0, target, 1.0, 0.0, plan);
      } else {
        for (std::size_t p = p0; p < p1; ++p) {
          const double d = density[p];
          if (d == 0.0) continue;
          const double* row = three_center.values.data() + p * naux;
          for (std::size_t q = 0; q < naux; ++q) target[q] += d * row[q];
        }
      }
    });
    if (!partial.empty()) {
      for (std::size_t tid = 0; tid < partial.size(); ++tid)
        for (std::size_t q = 0; q < naux; ++q) auxiliary_density[q] += partial[tid][q];
    }
  }

  // Step 2: coulomb[pair] = sum_Q B(pair, Q) * auxiliary_density[Q].
  // Pair-major three_center.values is already contiguous in Q with disjoint output rows.
  const unsigned nthreads =
      (can_parallel && pairs * naux >= 16384) ? runtime::web_threads::worker_count(pairs) : 1U;
  const auto plan = df_dense_plan(nthreads > 1U);
  runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
    const std::size_t p0 = (pairs * tid) / active;
    const std::size_t p1 = (pairs * (tid + 1)) / active;
    if (p0 >= p1) return;
    if (use_dense) {
      tensor::cpu_gemv('N', p1 - p0, naux, three_center.values.data() + p0 * naux,
                       auxiliary_density.data(), coulomb.data() + p0, 1.0, 0.0, plan);
    } else {
      for (std::size_t p = p0; p < p1; ++p) {
        const double* row = three_center.values.data() + p * naux;
        double sum = 0.0;
        for (std::size_t q = 0; q < naux; ++q) sum += row[q] * auxiliary_density[q];
        coulomb[p] = sum;
      }
    }
  });
  return coulomb;
}

std::vector<double> compute_col_b_norms_impl(const DensityFittingThreeCenter& three_center) {
  const std::size_t nbf = three_center.nbf;
  const std::size_t naux = three_center.naux;
  std::vector<double> max_sq;
  try {
    max_sq.assign(nbf, 0.0);
  } catch (const std::bad_alloc&) {
    return {};
  }
  const double* vals = three_center.values.data();
  const std::size_t total = nbf * nbf * naux;
  if (total >= 65536 && nbf >= 4) {
    const unsigned nthreads = runtime::web_threads::worker_count(nbf);
    std::vector<std::vector<double>> local_max_sq;
    try {
      local_max_sq.assign(nthreads, std::vector<double>(nbf, 0.0));
    } catch (const std::bad_alloc&) {
      local_max_sq.clear();
    }
    if (!local_max_sq.empty()) {
      std::atomic<bool> nonfinite{false};
      runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
        const std::size_t mu_begin = (nbf * tid) / active;
        const std::size_t mu_end = (nbf * (tid + 1)) / active;
        double* dst = local_max_sq[tid].data();
        for (std::size_t mu = mu_begin; mu < mu_end; ++mu) {
          if (nonfinite.load(std::memory_order_relaxed)) return;
          for (std::size_t lam = 0; lam < nbf; ++lam) {
            const double* row = vals + (mu * nbf + lam) * naux;
            double sum_sq = 0.0;
            for (std::size_t q = 0; q < naux; ++q) sum_sq += row[q] * row[q];
            if (!std::isfinite(sum_sq)) {
              nonfinite.store(true, std::memory_order_relaxed);
              return;
            }
            if (sum_sq > dst[lam]) dst[lam] = sum_sq;
          }
        }
      });
      if (nonfinite.load(std::memory_order_relaxed)) return {};
      for (const auto& local : local_max_sq) {
        for (std::size_t lam = 0; lam < nbf; ++lam) {
          if (local[lam] > max_sq[lam]) max_sq[lam] = local[lam];
        }
      }
      for (std::size_t lam = 0; lam < nbf; ++lam) max_sq[lam] = std::sqrt(max_sq[lam]);
      return max_sq;
    }
  }
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t lam = 0; lam < nbf; ++lam) {
      const double* row = vals + (mu * nbf + lam) * naux;
      double sum_sq = 0.0;
      for (std::size_t q = 0; q < naux; ++q) sum_sq += row[q] * row[q];
      if (!std::isfinite(sum_sq)) return {};
      if (sum_sq > max_sq[lam]) max_sq[lam] = sum_sq;
    }
  }
  for (std::size_t lam = 0; lam < nbf; ++lam) max_sq[lam] = std::sqrt(max_sq[lam]);
  return max_sq;
}

// Bound the worst-case exchange perturbation |K(E)_{mu nu}| induced by a density
// factorization residual E = L L^T - D using Cauchy-Schwarz across auxiliary indices:
//   |K(E)_{mu nu}| <= sum_{lam, sig} s[lam] * |E_{lam sig}| * s[sig],
// where s[lam] = max_mu ||B_{mu, lam, :}||_2. Rejects any factorization whose
// residual could perturb K beyond tolerance even when ||B|| is large and ||D|| is tiny.
bool exchange_residual_within_bound(const DensityFittingThreeCenter& three_center,
                                    const std::vector<double>& density,
                                    const std::vector<double>& residual,
                                    std::span<const double> precomputed_col_b_norm = {},
                                    std::vector<double>* lazy_col_b_norm = nullptr) {
  const std::size_t nbf = three_center.nbf;
  bool any_nonzero_residual = false;
  for (double r : residual) {
    if (!std::isfinite(r)) return false;
    if (r != 0.0) any_nonzero_residual = true;
  }
  if (!any_nonzero_residual) return true;
  std::vector<double> owned_col_b_norm;
  std::span<const double> col_b_norm = precomputed_col_b_norm;
  if (col_b_norm.size() != nbf) {
    if (lazy_col_b_norm && lazy_col_b_norm->size() == nbf) {
      col_b_norm = *lazy_col_b_norm;
    } else {
      owned_col_b_norm = compute_col_b_norms_impl(three_center);
      if (owned_col_b_norm.size() != nbf) return false;
      if (lazy_col_b_norm) {
        *lazy_col_b_norm = std::move(owned_col_b_norm);
        col_b_norm = *lazy_col_b_norm;
      } else {
        col_b_norm = owned_col_b_norm;
      }
    }
  }
  double err_k_bound = 0.0;
  double ref_k_bound = 0.0;
  for (std::size_t lam = 0; lam < nbf; ++lam) {
    const double s_lam = col_b_norm[lam];
    if (s_lam == 0.0) continue;
    for (std::size_t sig = 0; sig < nbf; ++sig) {
      const double scale = s_lam * col_b_norm[sig];
      if (scale == 0.0) continue;
      const std::size_t idx = lam * nbf + sig;
      err_k_bound += scale * std::abs(residual[idx]);
      ref_k_bound += scale * std::abs(density[idx]);
    }
  }
  if (!std::isfinite(err_k_bound) || !std::isfinite(ref_k_bound)) return false;
  if (ref_k_bound == 0.0) return err_k_bound == 0.0;
  return err_k_bound <= 1.0e-12 * std::max(1.0, ref_k_bound) &&
         err_k_bound <= 1.0e-11 * ref_k_bound;
}

// Verify an explicit occupied-orbital factor D == scale * C_occ * C_occ^T and
// return transposed scaled factors L^T (rank x nbf) so L * L^T == D.
bool try_prepare_explicit_factor(const DensityFittingThreeCenter& three_center,
                                 const DensityFittingOccupiedFactor* occupied,
                                 const std::vector<double>& density, std::size_t nbf,
                                 std::size_t max_rank, std::vector<double>& factors_t,
                                 std::size_t& rank_out,
                                 std::span<const double> precomputed_col_b_norm = {},
                                 std::vector<double>* lazy_col_b_norm = nullptr) {
  if (!occupied || occupied->nbf != nbf || occupied->nocc > max_rank ||
      !std::isfinite(occupied->occupation_scale) || occupied->occupation_scale < 0.0)
    return false;
  double max_abs_d = 0.0;
  if (!core::finite_max_abs(density, max_abs_d)) return false;
  // Accept a zero-rank hint only when the density is identically zero; a tiny
  // nonzero density can still produce O(1) exchange when ||B|| is large.
  if (occupied->nocc == 0 || occupied->occupation_scale == 0.0) {
    if (max_abs_d != 0.0) return false;
    factors_t.clear();
    rank_out = 0;
    return true;
  }
  const double tol = 1.0e-12 * std::max(1.0, max_abs_d);
  if (!occupied->coefficients) return false;
  const std::size_t rank = occupied->nocc;
  const double root_scale = std::sqrt(occupied->occupation_scale);
  std::vector<double> check;
  try {
    factors_t.resize(rank * nbf);
    check.resize(nbf * nbf);
  } catch (const std::bad_alloc&) {
    factors_t.clear();
    return false;
  }
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < rank; ++i) {
      const double value = occupied->coefficients[mu * rank + i];
      if (!std::isfinite(value)) return false;
      factors_t[i * nbf + mu] = root_scale * value;
    }
  }
  const auto plan = df_dense_plan(false);
  tensor::cpu_gemm('T', 'N', nbf, nbf, rank, factors_t.data(), factors_t.data(), check.data(), 1.0,
                   0.0, plan);
  for (std::size_t idx = 0; idx < check.size(); ++idx) {
    const double diff = check[idx] - density[idx];
    if (!std::isfinite(check[idx]) || std::abs(diff) > tol) {
      factors_t.clear();
      return false;
    }
    check[idx] = diff;
  }
  if (!exchange_residual_within_bound(three_center, density, check, precomputed_col_b_norm,
                                      lazy_col_b_norm)) {
    factors_t.clear();
    return false;
  }
  rank_out = rank;
  return true;
}

// Self-verifying complete-pivoting Cholesky factorization D = L * L^T for
// symmetric positive-semidefinite low-rank AO densities (e.g., RHF/RKS/UHF/UKS
// SCF densities of rank N_occ << N_bf). Outputs L^T (rank x nbf). Rejects
// asymmetric, indefinite, or high-rank densities cleanly for AO-density fallback.
bool try_factor_psd_density(const DensityFittingThreeCenter& three_center,
                            const std::vector<double>& density, std::size_t nbf,
                            std::size_t max_rank, std::vector<double>& factors_t,
                            std::size_t& rank_out,
                            std::span<const double> precomputed_col_b_norm = {},
                            std::vector<double>* lazy_col_b_norm = nullptr) {
  double max_abs_d = 0.0;
  for (std::size_t i = 0; i < nbf; ++i) {
    if (!core::update_finite_max_abs(max_abs_d, density[i * nbf + i])) return false;
    for (std::size_t j = i + 1; j < nbf; ++j) {
      const double a = density[i * nbf + j];
      const double b = density[j * nbf + i];
      if (!core::update_finite_max_abs(max_abs_d, a) || !core::update_finite_max_abs(max_abs_d, b))
        return false;
      if (std::abs(a - b) > 1.0e-13 * std::max({1.0, std::abs(a), std::abs(b)})) return false;
    }
  }
  if (max_abs_d == 0.0) {
    factors_t.clear();
    rank_out = 0;
    return true;
  }
  std::vector<double> residual;
  try {
    residual.resize(nbf * nbf);
  } catch (const std::bad_alloc&) {
    return false;
  }
  for (std::size_t i = 0; i < nbf; ++i) {
    residual[i * nbf + i] = density[i * nbf + i];
    for (std::size_t j = i + 1; j < nbf; ++j) {
      const double avg = 0.5 * (density[i * nbf + j] + density[j * nbf + i]);
      residual[i * nbf + j] = avg;
      residual[j * nbf + i] = avg;
    }
  }
  const double diag_tol = 1.0e-13 * max_abs_d;
  const double residual_tol = 1.0e-13 * std::max(1.0, max_abs_d);
  factors_t.clear();
  try {
    factors_t.reserve(max_rank * nbf);
  } catch (const std::bad_alloc&) {
    return false;
  }
  std::size_t rank = 0;
  while (rank < max_rank) {
    std::size_t pivot = 0;
    double best_diag = residual[0];
    for (std::size_t i = 1; i < nbf; ++i) {
      const double d = residual[i * nbf + i];
      if (d > best_diag) {
        best_diag = d;
        pivot = i;
      }
    }
    if (best_diag <= diag_tol) break;
    const double inv_root = 1.0 / std::sqrt(best_diag);
    const std::size_t row_offset = rank * nbf;
    factors_t.resize(row_offset + nbf);
    double* col = factors_t.data() + row_offset;
    const double* pivot_row = residual.data() + pivot * nbf;
    for (std::size_t i = 0; i < nbf; ++i) col[i] = pivot_row[i] * inv_root;
    for (std::size_t i = 0; i < nbf; ++i) {
      const double ci = col[i];
      if (ci == 0.0) continue;
      double* r_row = residual.data() + i * nbf;
      for (std::size_t j = 0; j < nbf; ++j) r_row[j] -= ci * col[j];
    }
    ++rank;
  }
  // Exact Schur-complement verification: R == D - L * L^T.
  for (double r : residual) {
    if (!std::isfinite(r) || std::abs(r) > residual_tol) {
      factors_t.clear();
      return false;
    }
  }
  if (!exchange_residual_within_bound(three_center, density, residual, precomputed_col_b_norm,
                                      lazy_col_b_norm)) {
    factors_t.clear();
    return false;
  }
  rank_out = rank;
  return true;
}

// Compute K = sum_Q (B_Q * L) * (B_Q * L)^T in O(N_aux * rank * N_bf^2) FLOPs,
// where `factors_t` is row-major L^T (rank x nbf). Batches small Q blocks so
// the outer rank-k accumulation hits optimal BLAS/Eigen inner-dimension sizes.
bool try_build_exchange_from_factors(const DensityFittingThreeCenter& three_center,
                                     const std::vector<double>& factors_t, std::size_t rank,
                                     std::vector<double>& exchange_out) {
  const std::size_t nbf = three_center.nbf;
  const std::size_t naux = three_center.naux;
  const std::size_t pairs = nbf * nbf;
  exchange_out.assign(pairs, 0.0);
  if (rank == 0) return true;

  const bool has_aux_major = !three_center.auxiliary_major_values.empty();
  const bool allow_threads = df_can_parallelize_with_dense_blas();
  unsigned nthreads = (allow_threads && naux >= 4 && pairs * rank >= 4096)
                          ? runtime::web_threads::worker_count(naux)
                          : 1U;
  std::size_t q_block = std::clamp<std::size_t>(128 / std::max<std::size_t>(1, rank), 1, 16);

  std::vector<std::vector<double>> local_k;
  std::vector<std::vector<double>> w_blocks;
  std::vector<std::vector<double>> bq_scratches;
  const auto allocate_workers = [&](unsigned workers, std::size_t block) {
    local_k.clear();
    w_blocks.clear();
    bq_scratches.clear();
    if (workers > 1U) local_k.assign(workers - 1U, std::vector<double>(pairs, 0.0));
    w_blocks.assign(workers, std::vector<double>(block * rank * nbf, 0.0));
    if (!has_aux_major) bq_scratches.assign(workers, std::vector<double>(pairs, 0.0));
  };
  try {
    allocate_workers(nthreads, q_block);
  } catch (const std::bad_alloc&) {
    nthreads = 1U;
    q_block = 1;
    try {
      allocate_workers(1U, 1);
    } catch (const std::bad_alloc&) {
      return false;
    }
  }

  const auto plan = df_dense_plan(nthreads > 1U);
  runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
    const std::size_t q_begin = (naux * tid) / active;
    const std::size_t q_end = (naux * (tid + 1)) / active;
    if (q_begin >= q_end) return;
    double* target_k = tid == 0 ? exchange_out.data() : local_k[tid - 1].data();
    double* w_block = w_blocks[tid].data();
    double* bq_scratch = has_aux_major ? nullptr : bq_scratches[tid].data();
    for (std::size_t q0 = q_begin; q0 < q_end; q0 += q_block) {
      const std::size_t count = std::min(q_block, q_end - q0);
      for (std::size_t dq = 0; dq < count; ++dq) {
        const std::size_t q = q0 + dq;
        const double* bq = nullptr;
        if (has_aux_major) {
          bq = three_center.auxiliary_major_values.data() + q * pairs;
        } else {
          for (std::size_t p = 0; p < pairs; ++p) bq_scratch[p] = three_center.values[p * naux + q];
          bq = bq_scratch;
        }
        // W_q (rank x nbf) = L^T (rank x nbf) * B_q^T (nbf x nbf) = (B_q * L)^T.
        double* w_q = w_block + dq * rank * nbf;
        tensor::cpu_gemm('N', 'T', rank, nbf, nbf, factors_t.data(), bq, w_q, 1.0, 0.0, plan);
      }
      // K += sum_{dq} W_q^T * W_q = W_block^T * W_block.
      tensor::cpu_gemm('T', 'N', nbf, nbf, count * rank, w_block, w_block, target_k, 1.0, 1.0,
                       plan);
    }
  });
  for (std::size_t idx = 0; idx < local_k.size(); ++idx)
    for (std::size_t p = 0; p < pairs; ++p) exchange_out[p] += local_k[idx][p];
  return true;
}

// Keep this hot scalar contraction aligned independently of surrounding
// dispatch changes. On GCC/Zen 2, a 16-byte function shift made the unchanged
// loops about 31% slower at nbf=16; 32-byte alignment restores the baseline
// without changing arithmetic or its reduction order. Other compilers may
// ignore this optional layout hint.
#if __has_cpp_attribute(gnu::aligned)
[[gnu::aligned(32)]]
#endif
std::vector<double> build_exchange(const DensityFittingThreeCenter& three_center,
                                   const std::vector<double>& density,
                                   const DensityFittingOccupiedFactor* occupied = nullptr,
                                   std::span<const double> precomputed_col_b_norm = {},
                                   std::vector<double>* lazy_col_b_norm = nullptr) {
#ifdef __EMSCRIPTEN__
  auto& rik_prof = runtime::web_phase_profile::active();
  ++rik_prof.rik_calls;
  runtime::web_phase_profile::ScopedTimer rik_timer(rik_prof.rik_build_seconds);
#endif
  const std::size_t nbf = three_center.nbf;
  const std::size_t naux = three_center.naux;
  const std::size_t pairs = nbf * nbf;

  constexpr std::size_t kDenseExchangeMinimum = 16;
  const bool use_dense_provider =
      nbf >= kDenseExchangeMinimum && tensor::cpu_dense_provider_available();

  // Attempt exact O(N_aux * N_occ * N_bf^2) occupied-orbital / low-rank PSD
  // DF-K whenever dense BLAS/Eigen is available (or an explicit occupied factor
  // is supplied). Falls back cleanly to exact AO-density DF-K for asymmetric,
  // indefinite, or high-rank densities.
  const std::size_t max_factor_rank = (nbf * 3) / 4;
  if (max_factor_rank > 0 && (use_dense_provider || occupied != nullptr)) {
    std::vector<double> factors_t;
    std::size_t rank = 0;
    const bool factored =
        try_prepare_explicit_factor(three_center, occupied, density, nbf, max_factor_rank,
                                    factors_t, rank, precomputed_col_b_norm, lazy_col_b_norm) ||
        (use_dense_provider &&
         try_factor_psd_density(three_center, density, nbf, max_factor_rank, factors_t, rank,
                                precomputed_col_b_norm, lazy_col_b_norm));
    if (factored) {
      std::vector<double> exchange;
      if (try_build_exchange_from_factors(three_center, factors_t, rank, exchange)) return exchange;
    }
  }

  std::vector<double> exchange(pairs, 0.0);
  if (use_dense_provider) {
    const bool has_aux_major = !three_center.auxiliary_major_values.empty();
    const bool allow_threads = df_can_parallelize_with_dense_blas();
    unsigned nthreads = (allow_threads && naux >= 4 && pairs * nbf >= 4096)
                            ? runtime::web_threads::worker_count(naux)
                            : 1U;
    std::vector<std::vector<double>> local_k;
    std::vector<std::vector<double>> transformed_scratches;
    std::vector<std::vector<double>> bq_scratches;
    const auto clear_workers = [&]() noexcept {
      local_k.clear();
      transformed_scratches.clear();
      bq_scratches.clear();
    };
    const auto allocate_workers = [&](unsigned workers) {
      clear_workers();
      // Resize each worker buffer directly without constructing a temporary
      // full-sized fill vector so a 1-worker retry only needs one scratch matrix.
      if (workers > 1U) {
        local_k.resize(workers - 1U);
        for (auto& buf : local_k) buf.assign(pairs, 0.0);
      }
      transformed_scratches.resize(workers);
      for (auto& buf : transformed_scratches) buf.assign(pairs, 0.0);
      if (!has_aux_major) {
        bq_scratches.resize(workers);
        for (auto& buf : bq_scratches) buf.assign(pairs, 0.0);
      }
    };
    bool dense_ready = true;
    try {
      allocate_workers(nthreads);
    } catch (const std::bad_alloc&) {
      nthreads = 1U;
      try {
        allocate_workers(1U);
      } catch (const std::bad_alloc&) {
        clear_workers();
        dense_ready = false;
      }
    }
    if (dense_ready) {
      const auto plan = df_dense_plan(nthreads > 1U);
      runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
        const std::size_t q_begin = (naux * tid) / active;
        const std::size_t q_end = (naux * (tid + 1)) / active;
        if (q_begin >= q_end) return;
        double* target_k = tid == 0 ? exchange.data() : local_k[tid - 1].data();
        double* transformed = transformed_scratches[tid].data();
        double* bq_scratch = has_aux_major ? nullptr : bq_scratches[tid].data();
        for (std::size_t q = q_begin; q < q_end; ++q) {
          const double* bq = nullptr;
          if (has_aux_major) {
            bq = three_center.auxiliary_major_values.data() + q * pairs;
          } else {
            for (std::size_t p = 0; p < pairs; ++p)
              bq_scratch[p] = three_center.values[p * naux + q];
            bq = bq_scratch;
          }
          tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bq, density.data(), transformed, 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, transformed, bq, target_k, 1.0, 1.0, plan);
        }
      });
      for (std::size_t idx = 0; idx < local_k.size(); ++idx)
        for (std::size_t p = 0; p < pairs; ++p) exchange[p] += local_k[idx][p];
      return exchange;
    }
  }

  std::vector<double> transformed_density(pairs, 0.0);
  // B is stored AO-pair-major, so one B_Q matrix is strided. The scalar path
  // stages one contiguous B_Q at a time rather than duplicating the tensor.
  std::vector<double> scalar_packed_auxiliary;
  std::vector<double> scalar_transpose;
  std::vector<double> auxiliary_exchange_row;
  if (three_center.auxiliary_major_values.empty() && nbf >= kDenseExchangeMinimum) {
    try {
      scalar_packed_auxiliary.resize(pairs);
    } catch (const std::bad_alloc&) {
      // Optional packing refusal retains the original strided contraction.
    }
  }
  if (!three_center.auxiliary_major_values.empty() || !scalar_packed_auxiliary.empty()) {
    // One AO matrix and one row enable both products' contiguous output lanes.
    // Optional scratch refusal retains the cached dot-product schedule below.
    try {
      scalar_transpose.resize(pairs);
      auxiliary_exchange_row.resize(nbf);
    } catch (const std::bad_alloc&) {
      std::vector<double>().swap(scalar_transpose);
      std::vector<double>().swap(auxiliary_exchange_row);
    }
  }

  for (std::size_t auxiliary = 0; auxiliary < naux; ++auxiliary) {
    if (!three_center.auxiliary_major_values.empty() || !scalar_packed_auxiliary.empty()) {
      const double* auxiliary_matrix = scalar_packed_auxiliary.data();
      if (scalar_packed_auxiliary.empty()) {
        auxiliary_matrix = three_center.auxiliary_major_values.data() + auxiliary * nbf * nbf;
      } else {
        for (std::size_t pair = 0; pair < scalar_packed_auxiliary.size(); ++pair)
          scalar_packed_auxiliary[pair] = three_center.values[pair * naux + auxiliary];
      }
      if (!scalar_transpose.empty())
        for (std::size_t row = 0; row < nbf; ++row)
          for (std::size_t column = 0; column < nbf; ++column)
            scalar_transpose[row * nbf + column] = auxiliary_matrix[column * nbf + row];
      std::fill(transformed_density.begin(), transformed_density.end(), 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        double* transformed_row = transformed_density.data() + mu * nbf;
        for (std::size_t kappa = 0; kappa < nbf; ++kappa) {
          const double factor = auxiliary_matrix[mu * nbf + kappa];
          const double* density_row = density.data() + kappa * nbf;
          // Contiguous output lanes preserve each element's kappa sum order.
          for (std::size_t lambda = 0; lambda < nbf; ++lambda)
            transformed_row[lambda] += factor * density_row[lambda];
        }
      }
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        const double* transformed_row = transformed_density.data() + mu * nbf;
        if (!scalar_transpose.empty()) {
          // A transposed panel handles nonsymmetric public tensors too; each
          // element retains the original lambda and outer auxiliary sum order.
          std::fill(auxiliary_exchange_row.begin(), auxiliary_exchange_row.end(), 0.0);
          for (std::size_t lambda = 0; lambda < nbf; ++lambda) {
            const double factor = transformed_row[lambda];
            const double* auxiliary_row = scalar_transpose.data() + lambda * nbf;
            for (std::size_t nu = 0; nu < nbf; ++nu)
              auxiliary_exchange_row[nu] += factor * auxiliary_row[nu];
          }
          for (std::size_t nu = 0; nu < nbf; ++nu)
            exchange[index(mu, nu, nbf)] += auxiliary_exchange_row[nu];
          continue;
        }
        for (std::size_t nu = 0; nu < nbf; ++nu) {
          const double* auxiliary_row = auxiliary_matrix + nu * nbf;
          double value = 0.0;
          for (std::size_t lambda = 0; lambda < nbf; ++lambda)
            value += transformed_row[lambda] * auxiliary_row[lambda];
          exchange[index(mu, nu, nbf)] += value;
        }
      }
      continue;
    }

    std::fill(transformed_density.begin(), transformed_density.end(), 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t lambda = 0; lambda < nbf; ++lambda) {
        double value = 0.0;
        for (std::size_t kappa = 0; kappa < nbf; ++kappa) {
          value += three_center.values[three_center_index(mu, kappa, auxiliary, nbf, naux)] *
                   density[index(kappa, lambda, nbf)];
        }
        transformed_density[index(mu, lambda, nbf)] = value;
      }
    }
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        double value = 0.0;
        for (std::size_t lambda = 0; lambda < nbf; ++lambda) {
          value += transformed_density[index(mu, lambda, nbf)] *
                   three_center.values[three_center_index(nu, lambda, auxiliary, nbf, naux)];
        }
        exchange[index(mu, nu, nbf)] += value;
      }
    }
  }
  return exchange;
}

void validate_density_fitting_derivative_data(const integrals::DensityFittingIntegralData& data) {
  if (data.nbf == 0 || data.naux == 0) {
    throw std::invalid_argument("DF derivative dimensions must be positive");
  }
  std::size_t matrix_elements = 0;
  std::size_t metric_elements = 0;
  std::size_t three_center_elements = 0;
  std::size_t derivative_metric_elements = 0;
  std::size_t derivative_three_center_elements = 0;
  if (!checked_multiply(data.nbf, data.nbf, matrix_elements) ||
      !checked_multiply(data.naux, data.naux, metric_elements) ||
      !checked_multiply(matrix_elements, data.naux, three_center_elements) ||
      !checked_multiply(data.ncoord, metric_elements, derivative_metric_elements) ||
      !checked_multiply(data.ncoord, three_center_elements, derivative_three_center_elements) ||
      data.metric.size() != metric_elements || data.three_center.size() != three_center_elements ||
      data.metric_derivative.size() != derivative_metric_elements ||
      data.three_center_derivative.size() != derivative_three_center_elements) {
    throw std::invalid_argument("DF derivative integral dimensions are inconsistent");
  }
  require_finite(data.metric, "DF metric entries must be finite");
  require_finite(data.three_center, "DF three-center entries must be finite");
  require_finite(data.metric_derivative, "DF metric derivative entries must be finite");
  require_finite(data.three_center_derivative, "DF three-center derivative entries must be finite");
}

std::vector<double> metric_pseudoinverse(const integrals::DensityFittingIntegralData& data,
                                         double relative_threshold) {
  const DensityFittingMetricFactor factor =
      factor_density_fitting_metric(data.metric, data.naux, relative_threshold);
  std::vector<double> inverse(data.naux * data.naux, 0.0);
  // The symmetric inverse square root is also a convenient, stable way to
  // construct the metric pseudoinverse: M+ = M^{-1/2} M^{-1/2}.
  constexpr std::size_t kDenseMetricMinimum = 16;
  if (data.naux >= kDenseMetricMinimum && tensor::cpu_dense_provider_available()) {
    const auto plan = df_dense_plan(false);
    tensor::cpu_gemm('N', 'T', data.naux, data.naux, data.naux, factor.inverse_square_root.data(),
                     factor.inverse_square_root.data(), inverse.data(), 1.0, 0.0, plan);
    return inverse;
  }
  for (std::size_t row = 0; row < data.naux; ++row) {
    for (std::size_t column = 0; column < data.naux; ++column) {
      double value = 0.0;
      for (std::size_t item = 0; item < data.naux; ++item) {
        value += factor.inverse_square_root[index(row, item, data.naux)] *
                 factor.inverse_square_root[index(column, item, data.naux)];
      }
      inverse[index(row, column, data.naux)] = value;
    }
  }
  return inverse;
}

void validate_gradient_density(const std::vector<double>& density, std::size_t nbf,
                               const char* description) {
  std::size_t matrix_elements = 0;
  if (!checked_multiply(nbf, nbf, matrix_elements) || density.size() != matrix_elements) {
    throw std::invalid_argument(description);
  }
  require_finite(density, description);
}

struct DensityFittingReverseWeights {
  std::vector<double> metric;
  std::vector<double> three_center;
};

void validate_density_fitting_value_data(const integrals::DensityFittingIntegralData& data) {
  std::size_t matrix_elements = 0;
  std::size_t metric_elements = 0;
  std::size_t three_center_elements = 0;
  if (data.nbf == 0 || data.naux == 0 || !checked_multiply(data.nbf, data.nbf, matrix_elements) ||
      !checked_multiply(data.naux, data.naux, metric_elements) ||
      !checked_multiply(matrix_elements, data.naux, three_center_elements) ||
      data.metric.size() != metric_elements || data.three_center.size() != three_center_elements) {
    throw std::invalid_argument("DF value integral dimensions are inconsistent");
  }
  require_finite(data.metric, "DF metric entries must be finite");
  require_finite(data.three_center, "DF three-center entries must be finite");
}

// Compute A^T * d where A is row-major (pairs x naux) and d has length pairs.
std::vector<double> contract_three_center_density(const double* three_center, std::size_t nbf,
                                                  std::size_t naux,
                                                  const std::vector<double>& density) {
  const std::size_t pairs = nbf * nbf;
  std::vector<double> charge(naux, 0.0);
  const bool use_dense = nbf >= 16 && tensor::cpu_dense_provider_available();
  const bool can_parallel = !use_dense || df_can_parallelize_with_dense_blas();
  unsigned nthreads =
      (can_parallel && pairs * naux >= 16384) ? runtime::web_threads::worker_count(pairs) : 1U;
  std::vector<std::vector<double>> partial;
  if (nthreads > 1U) {
    try {
      partial.assign(nthreads, std::vector<double>(naux, 0.0));
    } catch (const std::bad_alloc&) {
      partial.clear();
      nthreads = 1U;
    }
  }
  const auto plan = df_dense_plan(nthreads > 1U);
  runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
    const std::size_t p0 = (pairs * tid) / active;
    const std::size_t p1 = (pairs * (tid + 1)) / active;
    if (p0 >= p1) return;
    double* target = active > 1U ? partial[tid].data() : charge.data();
    if (use_dense) {
      tensor::cpu_gemv('T', p1 - p0, naux, three_center + p0 * naux, density.data() + p0, target,
                       1.0, 0.0, plan);
    } else {
      for (std::size_t p = p0; p < p1; ++p) {
        const double d = density[p];
        if (d == 0.0) continue;
        const double* row = three_center + p * naux;
        for (std::size_t q = 0; q < naux; ++q) target[q] += d * row[q];
      }
    }
  });
  for (const auto& local : partial)
    for (std::size_t q = 0; q < naux; ++q) charge[q] += local[q];
  return charge;
}

bool is_symmetric_matrix(const std::vector<double>& matrix, std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      if (matrix[i * n + j] != matrix[j * n + i]) return false;
    }
  }
  return true;
}

void accumulate_whitened_coulomb_weights(const double* fitted_values, std::size_t nbf,
                                         std::size_t naux, const std::vector<double>& density,
                                         double scale, std::vector<double>& fitted_weights) {
  if (scale == 0.0) return;
  const std::size_t pairs = nbf * nbf;
  const std::vector<double> charge =
      contract_three_center_density(fitted_values, nbf, naux, density);
  const unsigned w_threads = pairs * naux >= 16384 ? runtime::web_threads::worker_count(pairs) : 1U;
  runtime::web_threads::run_parallel(w_threads, [&](unsigned tid, unsigned active) {
    const std::size_t p0 = (pairs * tid) / active;
    const std::size_t p1 = (pairs * (tid + 1)) / active;
    for (std::size_t p = p0; p < p1; ++p) {
      const double density_value = scale * density[p];
      if (density_value == 0.0) continue;
      double* out_row = fitted_weights.data() + p * naux;
      for (std::size_t auxiliary = 0; auxiliary < naux; ++auxiliary)
        out_row[auxiliary] += density_value * charge[auxiliary];
    }
  });
}

// Stream exchange reverse weights directly into fitted_weights(p, q) in O(nbf^2)
// scratch per thread rather than materializing four O(nbf^2 * naux) copies
// (b_aux, response, bar_b_aux, mixed). Because the whitened metric is identity,
// bar_B_q = scale * (D^T B_q D + D B_q D^T), collapsing to 2*scale*(D B_q D)
// when D is symmetric.
void accumulate_whitened_exchange_weights(const double* fitted_values, const double* aux_major,
                                          std::size_t nbf, std::size_t naux,
                                          const std::vector<double>& density, double scale,
                                          std::vector<double>& fitted_weights) {
  if (scale == 0.0) return;
  const std::size_t pairs = nbf * nbf;
  const bool symmetric_density = is_symmetric_matrix(density, nbf);
  const bool allow_threads = df_can_parallelize_with_dense_blas();
  // Partition q in chunks aligned to 8 doubles (64-byte cache line) so workers
  // write disjoint columns of row-major fitted_weights without false sharing.
  constexpr std::size_t kAlign = 8;
  const std::size_t aligned_blocks = (naux + kAlign - 1) / kAlign;
  unsigned q_threads = (allow_threads && aligned_blocks >= 2 && pairs * nbf >= 4096)
                           ? runtime::web_threads::worker_count(aligned_blocks)
                           : 1U;
  const std::size_t buffers_per_thread = (aux_major ? 0U : 1U) + (symmetric_density ? 2U : 3U);
  std::vector<std::vector<double>> scratches;
  const auto allocate_scratches = [&](unsigned workers) {
    scratches.clear();
    scratches.resize(workers);
    for (auto& buf : scratches) buf.resize(buffers_per_thread * pairs);
  };
  try {
    allocate_scratches(q_threads);
  } catch (const std::bad_alloc&) {
    q_threads = 1U;
    allocate_scratches(1U);
  }
  const auto q_plan = df_dense_plan(q_threads > 1U);
  runtime::web_threads::run_parallel(q_threads, [&](unsigned tid, unsigned active) {
    const std::size_t b0 = (aligned_blocks * tid) / active;
    const std::size_t b1 = (aligned_blocks * (tid + 1)) / active;
    const std::size_t q0 = std::min(naux, b0 * kAlign);
    const std::size_t q1 = std::min(naux, b1 * kAlign);
    if (q0 >= q1) return;
    double* scratch = scratches[tid].data();
    double* bq_buf = aux_major ? nullptr : scratch;
    double* work1 = scratch + (aux_major ? 0U : pairs);
    double* work2 = work1 + pairs;
    double* work3 = symmetric_density ? nullptr : (work2 + pairs);
    for (std::size_t q = q0; q < q1; ++q) {
      const double* bq = aux_major ? (aux_major + q * pairs) : bq_buf;
      if (!aux_major) {
        for (std::size_t p = 0; p < pairs; ++p) bq_buf[p] = fitted_values[p * naux + q];
      }
      // work2 = D^T * B_q * D
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bq, density.data(), work1, 1.0, 0.0, q_plan);
      tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, density.data(), work1, work2, 1.0, 0.0, q_plan);
      if (symmetric_density) {
        const double factor = 2.0 * scale;
        for (std::size_t p = 0; p < pairs; ++p) fitted_weights[p * naux + q] += factor * work2[p];
      } else {
        // work3 = D * B_q * D^T
        tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, density.data(), bq, work1, 1.0, 0.0, q_plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, nbf, work1, density.data(), work3, 1.0, 0.0, q_plan);
        for (std::size_t p = 0; p < pairs; ++p)
          fitted_weights[p * naux + q] += scale * (work2[p] + work3[p]);
      }
    }
  });
}

bool verify_precomputed_three_center_matches(const integrals::DensityFittingIntegralData& data,
                                             const DensityFittingMetricFactor& factor,
                                             const DensityFittingThreeCenter& precomputed,
                                             bool& aux_major_verified) {
  aux_major_verified = false;
  const std::size_t naux = data.naux;
  const std::size_t pairs = data.nbf * data.nbf;
  if (precomputed.nbf != data.nbf || precomputed.naux != naux ||
      precomputed.effective_rank != factor.effective_rank ||
      precomputed.values.size() != pairs * naux) {
    return false;
  }
  // Verify B * v == A * (R * v) across two deterministic full-support probe
  // vectors in O(pairs * naux) time with O(pairs) scratch so stale geometries,
  // changed operators, or mutated caches never bypass exact whitened values.
  std::vector<double> v(naux), rv(naux);
  for (int probe = 0; probe < 2; ++probe) {
    double norm_sq = 0.0;
    for (std::size_t q = 0; q < naux; ++q) {
      const double x = probe == 0 ? std::cos(0.7 * static_cast<double>(q + 1))
                                  : std::sin(1.3 * static_cast<double>(q + 1));
      v[q] = x;
      norm_sq += x * x;
    }
    const double inv_norm = norm_sq > 0.0 ? 1.0 / std::sqrt(norm_sq) : 1.0;
    for (double& x : v) x *= inv_norm;
    for (std::size_t p = 0; p < naux; ++p) {
      const double* r_row = factor.inverse_square_root.data() + p * naux;
      double s = 0.0;
      for (std::size_t q = 0; q < naux; ++q) s += r_row[q] * v[q];
      rv[p] = s;
    }
    for (std::size_t row = 0; row < pairs; ++row) {
      const double* a_row = data.three_center.data() + row * naux;
      const double* b_row = precomputed.values.data() + row * naux;
      double expected = 0.0;
      double actual = 0.0;
      for (std::size_t q = 0; q < naux; ++q) {
        expected += a_row[q] * rv[q];
        actual += b_row[q] * v[q];
      }
      if (!std::isfinite(actual) ||
          std::abs(actual - expected) > 1e-10 * (1.0 + std::abs(expected))) {
        return false;
      }
    }
  }
  if (precomputed.auxiliary_major_values.size() == pairs * naux) {
    // Confirm the Q-major layout copy matches pair-major values bit-for-bit
    // before reading it directly; stale caches fall back to pair-major staging.
    constexpr std::size_t kTile = 32;
    const double* pair_major = precomputed.values.data();
    const double* aux_major = precomputed.auxiliary_major_values.data();
    bool match = true;
    for (std::size_t p0 = 0; p0 < pairs && match; p0 += kTile) {
      const std::size_t p1 = std::min(pairs, p0 + kTile);
      for (std::size_t q0 = 0; q0 < naux && match; q0 += kTile) {
        const std::size_t q1 = std::min(naux, q0 + kTile);
        for (std::size_t p = p0; p < p1 && match; ++p) {
          const double* pm = pair_major + p * naux;
          for (std::size_t q = q0; q < q1; ++q) {
            if (aux_major[q * pairs + p] != pm[q]) {
              match = false;
              break;
            }
          }
        }
      }
    }
    aux_major_verified = match;
  }
  return true;
}

void validate_weighted_df_gradient_geometry(const core::System& orbital_system,
                                            const core::System& auxiliary_system,
                                            const integrals::DensityFittingIntegralData& integrals,
                                            double omega, const char* label) {
  if (!std::isfinite(omega) || omega < 0.0)
    throw std::invalid_argument("DF range omega must be finite and nonnegative");
  if (orbital_system.atoms.size() != auxiliary_system.atoms.size() ||
      integrals.ncoord != orbital_system.atoms.size() * 3 ||
      integrals.nbf != molecule::ao_count(orbital_system) ||
      integrals.naux != molecule::ao_count(auxiliary_system)) {
    throw std::invalid_argument(label);
  }
  for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
    const auto& orb_atom = orbital_system.atoms[atom];
    const auto& aux_atom = auxiliary_system.atoms[atom];
    if (orb_atom.atomic_number != aux_atom.atomic_number ||
        orb_atom.position != aux_atom.position) {
      throw std::invalid_argument("DF weighted gradient orbital and auxiliary geometries differ");
    }
  }
}

DensityFittingReverseWeights density_fitting_reverse_weights(
    const integrals::DensityFittingIntegralData& data,
    const std::vector<std::pair<const std::vector<double>*, JkCoefficients>>& terms,
    double relative_threshold, const DensityFittingThreeCenter* precomputed = nullptr) {
  validate_density_fitting_value_data(data);
  const auto factor = factor_density_fitting_metric(data.metric, data.naux, relative_threshold);
  const auto& root = factor.inverse_square_root;
  const auto naux = data.naux;
  const auto pairs = data.nbf * data.nbf;
  const bool allow_threads = df_can_parallelize_with_dense_blas();
  const unsigned p_threads = (allow_threads && pairs >= 64 && pairs * naux >= 16384)
                                 ? runtime::web_threads::worker_count(pairs)
                                 : 1U;
  const auto p_plan = df_dense_plan(p_threads > 1U);
  const auto serial_plan = df_dense_plan(false);
  // Differentiate A M^{-1/2}, not an AO-space Gram followed by d(M+).
  // LR metrics can retain eigenvalues ten orders below their largest mode;
  // forming the raw Gram first loses its small spectral seeds, which d(M+)
  // then amplifies by two inverse powers of the metric eigenvalue.
  bool aux_major_verified = false;
  const bool reuse_precomputed =
      precomputed != nullptr &&
      verify_precomputed_three_center_matches(data, factor, *precomputed, aux_major_verified);
  std::vector<double> owned_fitted_values;
  const double* fitted_values = nullptr;
  const double* aux_major = nullptr;
  if (reuse_precomputed) {
    fitted_values = precomputed->values.data();
    if (aux_major_verified) aux_major = precomputed->auxiliary_major_values.data();
  } else {
    owned_fitted_values.resize(pairs * naux);
    runtime::web_threads::run_parallel(p_threads, [&](unsigned tid, unsigned active) {
      const std::size_t r0 = (pairs * tid) / active;
      const std::size_t r1 = (pairs * (tid + 1)) / active;
      if (r0 >= r1) return;
      tensor::cpu_gemm('N', 'N', r1 - r0, naux, naux, data.three_center.data() + r0 * naux,
                       root.data(), owned_fitted_values.data() + r0 * naux, 1.0, 0.0, p_plan);
    });
    fitted_values = owned_fitted_values.data();
  }

  std::vector<double> fitted_weights(pairs * naux, 0.0);
  for (const auto& [density, coefficients] : terms) {
    if (!density || !std::isfinite(coefficients.coulomb) || !std::isfinite(coefficients.exchange))
      throw std::invalid_argument("DF weighted gradient coefficients are invalid");
    validate_gradient_density(*density, data.nbf, "DF weighted gradient density is inconsistent");
    accumulate_whitened_coulomb_weights(fitted_values, data.nbf, naux, *density,
                                        coefficients.coulomb, fitted_weights);
    accumulate_whitened_exchange_weights(fitted_values, aux_major, data.nbf, naux, *density,
                                         0.5 * coefficients.exchange, fitted_weights);
  }
  // Release any locally formed B = A M^{-1/2} before metric/root contraction.
  std::vector<double>().swap(owned_fitted_values);

  // Compute bar_R = A^T * fitted_weights BEFORE transforming fitted_weights in-place.
  std::vector<double> root_weights(naux * naux, 0.0);
  if (p_threads > 1U && naux <= 512 && pairs >= 256) {
    std::vector<std::vector<double>> partial;
    bool allocated = true;
    try {
      partial.assign(p_threads - 1U, std::vector<double>(naux * naux, 0.0));
    } catch (const std::bad_alloc&) {
      allocated = false;
    }
    if (allocated) {
      runtime::web_threads::run_parallel(p_threads, [&](unsigned tid, unsigned active) {
        const std::size_t r0 = (pairs * tid) / active;
        const std::size_t r1 = (pairs * (tid + 1)) / active;
        if (r0 >= r1) return;
        double* target = tid == 0 ? root_weights.data() : partial[tid - 1].data();
        tensor::cpu_gemm('T', 'N', naux, naux, r1 - r0, data.three_center.data() + r0 * naux,
                         fitted_weights.data() + r0 * naux, target, 1.0, 0.0, p_plan);
      });
      for (const auto& local : partial)
        for (std::size_t i = 0; i < root_weights.size(); ++i) root_weights[i] += local[i];
    } else {
      tensor::cpu_gemm('T', 'N', naux, naux, pairs, data.three_center.data(), fitted_weights.data(),
                       root_weights.data(), 1.0, 0.0, serial_plan);
    }
  } else {
    tensor::cpu_gemm('T', 'N', naux, naux, pairs, data.three_center.data(), fitted_weights.data(),
                     root_weights.data(), 1.0, 0.0, serial_plan);
  }

  // Transform fitted_weights = fitted_weights * root^T in-place via bounded row
  // tiles so weights.three_center reuses fitted_weights with zero second O(N^2 * N_aux)
  // allocation.
  constexpr std::size_t kRowTile = 64;
  unsigned t_threads = p_threads;
  std::vector<std::vector<double>> row_tiles;
  try {
    row_tiles.assign(t_threads, std::vector<double>(std::min(kRowTile, pairs) * naux));
  } catch (const std::bad_alloc&) {
    t_threads = 1U;
    row_tiles.assign(1U, std::vector<double>(std::min(kRowTile, pairs) * naux));
  }
  const auto t_plan = df_dense_plan(t_threads > 1U);
  runtime::web_threads::run_parallel(t_threads, [&](unsigned tid, unsigned active) {
    const std::size_t r0 = (pairs * tid) / active;
    const std::size_t r1 = (pairs * (tid + 1)) / active;
    double* tile = row_tiles[tid].data();
    for (std::size_t rb = r0; rb < r1; rb += kRowTile) {
      const std::size_t rows = std::min(kRowTile, r1 - rb);
      double* slice = fitted_weights.data() + rb * naux;
      tensor::cpu_gemm('N', 'T', rows, naux, naux, slice, root.data(), tile, 1.0, 0.0, t_plan);
      std::copy_n(tile, rows * naux, slice);
    }
  });

  DensityFittingReverseWeights weights;
  weights.three_center = std::move(fitted_weights);
  weights.metric = density_fitting_metric_inverse_square_root_response(
      data.metric, root, root_weights, naux, relative_threshold);
  return weights;
}

// Pure-Coulomb rank-1 DF weighted gradient: for c_K == 0,
//   fitted_weights(p, q) = c_J * D(p) * (R * (A^T * D))(q),
//   three_center_weights(p, s) = D(p) * (c_J * R * (R * (A^T * D)))(s),
//   root_weights(a, b) = (A^T * D)(a) * (c_J * (R * (A^T * D))(b)),
// eliminating ALL O(nbf^2 * naux) weight buffers during pure-DFT DF forces.
std::vector<double> build_pure_coulomb_df_weighted_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    const integrals::DensityFittingIntegralData& integrals, const std::vector<double>& density,
    double relative_threshold, double coulomb_coefficient, double omega) {
  validate_density_fitting_value_data(integrals);
  validate_gradient_density(density, integrals.nbf, "DF weighted gradient density is inconsistent");
  const std::size_t naux = integrals.naux;
  const auto factor = factor_density_fitting_metric(integrals.metric, naux, relative_threshold);
  if (coulomb_coefficient == 0.0) return std::vector<double>(integrals.ncoord, 0.0);
  const auto& root = factor.inverse_square_root;
  const std::vector<double> raw_charge =
      contract_three_center_density(integrals.three_center.data(), integrals.nbf, naux, density);
  const auto serial_plan = df_dense_plan(false);
  const bool use_dense = integrals.nbf >= 16 && tensor::cpu_dense_provider_available();
  std::vector<double> charge(naux, 0.0);
  std::vector<double> gamma(naux, 0.0);
  if (use_dense) {
    tensor::cpu_gemv('T', naux, naux, root.data(), raw_charge.data(), charge.data(), 1.0, 0.0,
                     serial_plan);
    tensor::cpu_gemv('N', naux, naux, root.data(), charge.data(), gamma.data(), coulomb_coefficient,
                     0.0, serial_plan);
  } else {
    for (std::size_t q = 0; q < naux; ++q) {
      double s = 0.0;
      for (std::size_t p = 0; p < naux; ++p) s += root[index(p, q, naux)] * raw_charge[p];
      charge[q] = s;
    }
    for (std::size_t s = 0; s < naux; ++s) {
      double acc = 0.0;
      for (std::size_t q = 0; q < naux; ++q) acc += root[index(s, q, naux)] * charge[q];
      gamma[s] = coulomb_coefficient * acc;
    }
  }
  std::vector<double> root_weights(naux * naux, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    const double va = raw_charge[a];
    if (va == 0.0) continue;
    double* row = root_weights.data() + a * naux;
    for (std::size_t b = 0; b < naux; ++b) row[b] = va * (coulomb_coefficient * charge[b]);
  }
  const std::vector<double> metric_weights = density_fitting_metric_inverse_square_root_response(
      integrals.metric, root, root_weights, naux, relative_threshold);
  return integrals::contract_weighted_range_density_fitting_derivative_factored(
      orbital_system, auxiliary_system, metric_weights, density, gamma, omega);
}
std::size_t workspace_bytes(std::size_t ao_pair_tile, std::size_t auxiliary_tile,
                            std::size_t batch_size, std::size_t nbf, std::size_t naux,
                            std::size_t metric_bytes, std::size_t fixed_device_bytes,
                            bool generated_source, bool occupied_exchange,
                            bool retain_three_center = false,
                            std::optional<std::size_t> quoted_metric_workspace = std::nullopt) {
  // The CUDA plan keeps seven AO matrices and one auxiliary vector for the
  // complete batch.  Its streamed tile rounds the logical AO-pair budget up
  // to a whole row, so account for that physical capacity rather than the
  // planner's logical pair count. Setup/factorization storage is also charged
  // for every batch metric. This makes the planner's byte budget a conservative
  // bound on the actual device allocation, not just on one contraction tile.
  const long double matrix_elements =
      static_cast<long double>(batch_size) * static_cast<long double>(nbf) * nbf;
  const long double tensor_elements = matrix_elements * naux;
  const long double staged_rows = std::min<std::size_t>(
      nbf, std::max<std::size_t>(1, ao_pair_tile / std::max<std::size_t>(1, nbf)));
  const long double staged_pairs = staged_rows * nbf;
  const long double tile_elements = staged_pairs * auxiliary_tile;
  const bool resident =
      retain_three_center || (auxiliary_tile == naux && ao_pair_tile == nbf * nbf);
  // Setup transfers two metric matrices and the spectrum to the value owner.
  // The pre-existing extra metric reservation also covers an optional inverse
  // Cholesky factor retained by a full-rank single-packed owner. Moving its
  // setup slot to the live set cannot exceed this conservative phase bound.
  // The remaining scaled metric, scales and metric solver workspace die before
  // any lazy SCF/final-state allocation can be requested. Account for their
  // disjoint lifetimes rather than spending the same budget on both phases.
  const long double retained_metric_doubles =
      static_cast<long double>(batch_size) * (2.0L * naux * naux + naux);
  const long double setup_doubles =
      static_cast<long double>(batch_size) * (1.0L * naux * naux + naux);
  // Metric setup and compact SCF use different solvers and dimensions. Both
  // have a fixed workspace floor; a quadratic-only metric estimate can admit
  // a tile that leaves no room for the actual small-system provider query.
  // Charge both owners conservatively, matching the native diagnostic, and
  // reject provider queries that exceed these shape-only allowances.
  const long double setup_workspace_bytes =
      quoted_metric_workspace ? *quoted_metric_workspace : df_eigen_workspace_allowance(naux);
  const long double contraction_doubles =
      7.0L * matrix_elements + static_cast<long double>(batch_size) * naux + 3.0L * tile_elements +
      (resident ? 0.0L : tile_elements) +
      (resident ? tensor_elements * (generated_source ? 1.0L : 2.0L) : 0.0L);
  // Generated response staging has its own budget in the finalizer; this
  // planner covers value/SCF storage and reserves no retired coordinate scratch.
  // One-electron/Pulay assembly and the lazy device SCF driver retain up to
  // twenty AO matrices and one graph reservation per active batch item.
  // Only occupied mode adds two factor matrices and their generation controls.
  // These match the native plan's conservative RHF/UHF lazy-state allowance. Include the small
  // convergence/occupation vectors too; a positive budget cannot be spent
  // entirely before SCF state is allocated.
  const long double one_electron_doubles = (occupied_exchange ? 23.0L : 21.0L) * matrix_elements;
  const long double control_bytes =
      static_cast<long double>(batch_size) *
      (16 * sizeof(double) + 2 * sizeof(std::int32_t) + 2 * sizeof(std::uint8_t) +
       sizeof(std::uint32_t) + (occupied_exchange ? 2 * sizeof(std::uint32_t) + sizeof(int) : 0));
  const long double scf_bytes =
      control_bytes + sizeof(std::uint64_t) + df_scf_workspace_allowance(nbf, batch_size) +
      static_cast<long double>(df_eigen_device_reservation(nbf)) +
      static_cast<long double>(df_final_snapshot_device_reservation(nbf, batch_size) +
                               df_final_validation_device_reservation(nbf)) +
      one_electron_doubles * sizeof(double);
  const long double bytes =
      static_cast<long double>(fixed_device_bytes) +
      static_cast<long double>(batch_size) * sizeof(int) +   // metric solver status
      static_cast<long double>(metric_bytes) * batch_size +  // optional retained factor root
      (retained_metric_doubles + contraction_doubles) * sizeof(double) +
      std::max(setup_doubles * sizeof(double) + setup_workspace_bytes, scf_bytes);
  if (bytes > static_cast<long double>(std::numeric_limits<std::size_t>::max())) {
    return std::numeric_limits<std::size_t>::max();
  }
  return static_cast<std::size_t>(bytes);
}

}  // namespace

bool cpu_materialized_df_derivatives_requested() noexcept {
  const char* value = std::getenv("GENERATIVEQC_CPU_DF_MATERIALIZED_DERIVATIVES");
  return value && value[0] == '1' && value[1] == '\0';
}

std::vector<double> density_fitting_metric_pseudoinverse(
    const integrals::DensityFittingIntegralData& integrals, double relative_threshold) {
  validate_density_fitting_derivative_data(integrals);
  return metric_pseudoinverse(integrals, relative_threshold);
}

std::vector<double> density_fitting_metric_inverse_response(const std::vector<double>& metric,
                                                            const std::vector<double>& inverse,
                                                            const std::vector<double>& response,
                                                            std::size_t n,
                                                            double relative_threshold) {
  return integrals::density_fitting_metric_response(metric, inverse, response, n,
                                                    relative_threshold,
                                                    tensor::SymmetricMatrixFunction::pseudoinverse);
}

std::vector<double> density_fitting_metric_inverse_square_root_response(
    const std::vector<double>& metric, const std::vector<double>& inverse_square_root,
    const std::vector<double>& response, std::size_t n, double relative_threshold) {
  return integrals::density_fitting_metric_response(metric, inverse_square_root, response, n,
                                                    relative_threshold,
                                                    tensor::SymmetricMatrixFunction::inverse_sqrt);
}

DensityFittingMetricFactor factor_density_fitting_metric(const std::vector<double>& metric,
                                                         std::size_t dimension,
                                                         double relative_threshold) {
  return integrals::factor_density_fitting_metric(metric, dimension, relative_threshold);
}

DensityFittingThreeCenter orthonormalize_density_fitting_three_center(
    const std::vector<double>& three_center, std::size_t nbf,
    const DensityFittingMetricFactor& metric_factor, bool build_auxiliary_major) {
  const std::size_t naux = metric_factor.dimension;
  const std::size_t tensor_elements = checked_three_center_elements(nbf, naux);
  const std::size_t metric_elements =
      checked_matrix_elements(naux, "DF metric factor dimension is invalid");
  if (three_center.size() != tensor_elements ||
      metric_factor.inverse_square_root.size() != metric_elements ||
      metric_factor.effective_rank == 0 || metric_factor.effective_rank > naux) {
    throw std::invalid_argument("DF three-center tensor and metric factor are inconsistent");
  }
  require_finite(three_center, "DF three-center entries must be finite");
  require_finite(metric_factor.inverse_square_root, "DF metric factor entries must be finite");

  DensityFittingThreeCenter result{
      nbf, naux, metric_factor.effective_rank, std::vector<double>(tensor_elements, 0.0), {},
  };
  const std::size_t pairs = nbf * nbf;
  constexpr std::size_t kDenseTransformMinimum = 16;
  const bool use_dense = nbf >= kDenseTransformMinimum && tensor::cpu_dense_provider_available();
  const bool can_parallel = !use_dense || df_can_parallelize_with_dense_blas();
  const unsigned nthreads = (can_parallel && pairs >= 64 && pairs * naux >= 16384)
                                ? runtime::web_threads::worker_count(pairs)
                                : 1U;
  if (use_dense) {
    const auto plan = df_dense_plan(nthreads > 1U);
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
      const std::size_t r0 = (pairs * tid) / active;
      const std::size_t r1 = (pairs * (tid + 1)) / active;
      if (r0 >= r1) return;
      tensor::cpu_gemm('N', 'N', r1 - r0, naux, naux, three_center.data() + r0 * naux,
                       metric_factor.inverse_square_root.data(), result.values.data() + r0 * naux,
                       1.0, 0.0, plan);
    });
  } else {
    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
      const std::size_t r0 = (pairs * tid) / active;
      const std::size_t r1 = (pairs * (tid + 1)) / active;
      for (std::size_t pair = r0; pair < r1; ++pair) {
        const double* src = three_center.data() + pair * naux;
        double* dst = result.values.data() + pair * naux;
        for (std::size_t target = 0; target < naux; ++target) {
          double value = 0.0;
          for (std::size_t source = 0; source < naux; ++source) {
            value += src[source] * metric_factor.inverse_square_root[index(source, target, naux)];
          }
          dst[target] = value;
        }
      }
    });
  }

  constexpr std::size_t kPersistentDenseExchangeMinimum = 16;
  bool keep_auxiliary_major = build_auxiliary_major && nbf >= kPersistentDenseExchangeMinimum &&
                              tensor::cpu_dense_provider_available();
#ifdef __EMSCRIPTEN__
  // Bound retained Q-major cache under browser WASM32 linear-memory caps;
  // exchange SCF and reverse weights stream cleanly from row-major values.
  if (keep_auxiliary_major && tensor_elements > (32ULL << 20) / sizeof(double)) {
    keep_auxiliary_major = false;
  }
#endif
  if (keep_auxiliary_major) {
    try {
      result.auxiliary_major_values.resize(tensor_elements);
      transpose_pair_to_aux_major(result.values.data(), result.auxiliary_major_values.data(), pairs,
                                  naux);
    } catch (const std::bad_alloc&) {
      std::vector<double>().swap(result.auxiliary_major_values);
    }
  }
  return result;
}

namespace detail {

void validate_density_fitting_three_center(const DensityFittingThreeCenter& three_center) {
  validate_three_center(three_center);
}

std::vector<double> compute_density_fitting_col_norms(
    const DensityFittingThreeCenter& three_center) {
  return compute_col_b_norms_impl(three_center);
}

DensityFittingRhfJk build_density_fitting_rhf_jk_validated(
    const DensityFittingThreeCenter& three_center, std::span<const double> col_b_norm,
    const std::vector<double>& density, JkTermSelection terms,
    const DensityFittingOccupiedFactor* occupied) {
  const std::size_t matrix_elements =
      checked_matrix_elements(three_center.nbf, "DF orbital dimension is invalid");
  validate_density(density, matrix_elements);
  DensityFittingRhfJk result;
  result.nbf = three_center.nbf;
  result.coulomb_exchange_work = CoulombExchangeWork::empty();
  if (terms.coulomb) {
    result.coulomb = build_coulomb(three_center, density);
    ++result.coulomb_exchange_work.coulomb_applications;
  }
  if (terms.exchange) {
    result.exchange = build_exchange(three_center, density, occupied, col_b_norm);
    ++result.coulomb_exchange_work.exchange_applications;
  }
  return result;
}

DensityFittingUhfJk build_density_fitting_uhf_jk_validated(
    const DensityFittingThreeCenter& three_center, std::span<const double> col_b_norm,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    JkTermSelection terms, const DensityFittingOccupiedFactor* alpha_occupied,
    const DensityFittingOccupiedFactor* beta_occupied) {
  const std::size_t matrix_elements =
      checked_matrix_elements(three_center.nbf, "DF orbital dimension is invalid");
  validate_density(alpha_density, matrix_elements);
  validate_density(beta_density, matrix_elements);
  std::vector<double> total_density;
  if (terms.coulomb) {
    total_density.resize(matrix_elements);
    for (std::size_t element = 0; element < matrix_elements; ++element)
      total_density[element] = alpha_density[element] + beta_density[element];
  }
  DensityFittingUhfJk result;
  result.nbf = three_center.nbf;
  result.coulomb_exchange_work = CoulombExchangeWork::empty();
  if (terms.coulomb) {
    result.coulomb = build_coulomb(three_center, total_density);
    ++result.coulomb_exchange_work.coulomb_applications;
  }
  if (terms.exchange) {
    std::vector<double> lazy_col_b_norm;
    result.alpha_exchange =
        build_exchange(three_center, alpha_density, alpha_occupied, col_b_norm, &lazy_col_b_norm);
    ++result.coulomb_exchange_work.exchange_applications;
    result.beta_exchange =
        build_exchange(three_center, beta_density, beta_occupied, col_b_norm, &lazy_col_b_norm);
    ++result.coulomb_exchange_work.exchange_applications;
  }
  return result;
}

}  // namespace detail

DensityFittingRhfJk build_density_fitting_rhf_jk(const DensityFittingThreeCenter& three_center,
                                                 const std::vector<double>& density,
                                                 JkTermSelection terms,
                                                 const DensityFittingOccupiedFactor* occupied) {
  validate_three_center(three_center);
  return detail::build_density_fitting_rhf_jk_validated(three_center, {}, density, terms, occupied);
}

DensityFittingUhfJk build_density_fitting_uhf_jk(
    const DensityFittingThreeCenter& three_center, const std::vector<double>& alpha_density,
    const std::vector<double>& beta_density, JkTermSelection terms,
    const DensityFittingOccupiedFactor* alpha_occupied,
    const DensityFittingOccupiedFactor* beta_occupied) {
  validate_three_center(three_center);
  return detail::build_density_fitting_uhf_jk_validated(
      three_center, {}, alpha_density, beta_density, terms, alpha_occupied, beta_occupied);
}

StreamedCoulombDfScfState prepare_streamed_coulomb_df_scf(const core::System& orbital_system,
                                                          const core::System& auxiliary_system,
                                                          double relative_threshold,
                                                          double screening_tolerance) {
#ifdef __EMSCRIPTEN__
  runtime::web_phase_profile::ScopedTimer rij_prep_timer(
      runtime::web_phase_profile::active().rij_prep_seconds);
#endif
  StreamedCoulombDfScfState state;
  state.integrals =
      integrals::prepare_streamed_coulomb_df(orbital_system, auxiliary_system, screening_tolerance);
  const std::size_t naux = state.integrals.naux;
  state.metric_factor =
      factor_density_fitting_metric(state.integrals.metric, naux, relative_threshold);
  state.metric_pseudoinverse.assign(checked_matrix_elements(naux, "DF metric dimension is invalid"),
                                    0.0);
  const auto& root = state.metric_factor.inverse_square_root;
  if (naux >= 16) {
    const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::automatic,
                                     tensor::CpuLinalgThreadOwnership::task_parallel, 1};
    tensor::cpu_gemm('N', 'T', naux, naux, naux, root.data(), root.data(),
                     state.metric_pseudoinverse.data(), 1.0, 0.0, plan);
  } else {
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t q = p; q < naux; ++q) {
        double acc = 0.0;
        for (std::size_t k = 0; k < naux; ++k) {
          acc += root[index(p, k, naux)] * root[index(q, k, naux)];
        }
        state.metric_pseudoinverse[index(p, q, naux)] = acc;
        state.metric_pseudoinverse[index(q, p, naux)] = acc;
      }
    }
  }
#ifdef __EMSCRIPTEN__
  {
    auto& prof = runtime::web_phase_profile::active();
    prof.rij_nbf = state.integrals.nbf;
    prof.rij_naux = state.integrals.naux;
    const auto& shells = orbital_system.shells;
    const std::size_t nsh = shells.size();
    const double max_aux = state.integrals.max_auxiliary_shell_bound;
    const double tol = std::max(1.0e-12, screening_tolerance);
    std::size_t kept_sh = 0, kept_ao = 0, pidx = 0;
    for (std::size_t i = 0; i < nsh; ++i) {
      const std::size_t ni =
          molecule::shell_ao_count(shells[i].angular_momentum, orbital_system.basis_representation);
      for (std::size_t j = i; j < nsh; ++j, ++pidx) {
        const std::size_t nj = molecule::shell_ao_count(shells[j].angular_momentum,
                                                        orbital_system.basis_representation);
        if (pidx < state.integrals.orbital_pair_bounds.size() &&
            state.integrals.orbital_pair_bounds[pidx] * max_aux >= tol) {
          ++kept_sh;
          kept_ao += (i == j) ? (ni * (ni + 1)) / 2 : (ni * nj);
        }
      }
    }
    prof.rij_screened_shell_pairs = kept_sh;
    prof.rij_screened_ao_pairs = kept_ao;
  }
#endif
  return state;
}

#ifdef __EMSCRIPTEN__
namespace {
ExternalStreamedRijCallback g_external_streamed_rij_callback = nullptr;
ExternalStreamedRikCallback g_external_streamed_rik_callback = nullptr;
}  // namespace

void set_external_streamed_rij_callback(ExternalStreamedRijCallback callback) noexcept {
  g_external_streamed_rij_callback = callback;
}

void set_external_streamed_rik_callback(ExternalStreamedRikCallback callback) noexcept {
  g_external_streamed_rik_callback = callback;
}
#endif

std::vector<double> build_streamed_density_fitting_coulomb(
    const StreamedCoulombDfScfState& state, const std::vector<double>& total_density) {
#ifdef __EMSCRIPTEN__
  auto& web_prof = runtime::web_phase_profile::active();
  ++web_prof.rij_calls;
  runtime::web_phase_profile::ScopedTimer rij_build_timer(web_prof.rij_build_seconds);
#endif
  const std::size_t nbf = state.integrals.nbf;
  const std::size_t naux = state.integrals.naux;
  const std::size_t matrix_elements =
      checked_matrix_elements(nbf, "DF orbital dimension is invalid");
  validate_density(total_density, matrix_elements);
  if (state.metric_factor.dimension != naux ||
      state.metric_factor.inverse_square_root.size() != naux * naux) {
    throw std::invalid_argument("streamed DF metric factor is inconsistent");
  }

  const bool profile_enabled = []() {
    const char* env = std::getenv("GENERATIVEQC_CPU_DF_PROFILE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  const bool incremental_enabled = []() {
    const char* env = std::getenv("GENERATIVEQC_CPU_DF_INCREMENTAL");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();

  const auto eval_direct = [&](const std::vector<double>& density, double screening_scale,
                               const char* mode_label, double max_delta_report) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = profile_enabled ? Clock::now() : Clock::time_point{};
    // Pass 1: gamma = A^T * D in O(N_aux) RAM.
    const std::vector<double> raw_charge = [&]() {
#ifdef __EMSCRIPTEN__
      runtime::web_phase_profile::ScopedTimer p1_timer(web_prof.rij_pass1_seconds);
#endif
      return integrals::streamed_df_coulomb_gamma(state.integrals, density, screening_scale);
    }();
    const auto t1 = profile_enabled ? Clock::now() : Clock::time_point{};

    // Apply M^+ = R * R^T in factored form (q = R^T * gamma, c = R * q) so
    // conditioning matches orthonormalized dense DF (sqrt(kappa(M)) instead of kappa(M)).
    const auto& root = state.metric_factor.inverse_square_root;
    std::vector<double> charge(naux, 0.0);
    std::vector<double> coeffs(naux, 0.0);
    {
#ifdef __EMSCRIPTEN__
      runtime::web_phase_profile::ScopedTimer m_timer(web_prof.rij_metric_seconds);
#endif
      if (naux >= 16 && tensor::cpu_dense_provider_available()) {
        const auto plan = df_dense_plan(false);
        tensor::cpu_gemv('T', naux, naux, root.data(), raw_charge.data(), charge.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemv('N', naux, naux, root.data(), charge.data(), coeffs.data(), 1.0, 0.0,
                         plan);
      } else {
        for (std::size_t q = 0; q < naux; ++q) {
          double s = 0.0;
          for (std::size_t p = 0; p < naux; ++p) s += root[index(p, q, naux)] * raw_charge[p];
          charge[q] = s;
        }
        for (std::size_t p = 0; p < naux; ++p) {
          double s = 0.0;
          for (std::size_t q = 0; q < naux; ++q) s += root[index(p, q, naux)] * charge[q];
          coeffs[p] = s;
        }
      }
    }
    const auto t2 = profile_enabled ? Clock::now() : Clock::time_point{};

    // Pass 2: J = A * c in O(N_bf^2) RAM.
    std::vector<double> potential = [&]() {
#ifdef __EMSCRIPTEN__
      runtime::web_phase_profile::ScopedTimer p2_timer(web_prof.rij_pass2_seconds);
#endif
      return integrals::streamed_df_coulomb_potential(state.integrals, coeffs, screening_scale);
    }();
    if (profile_enabled) {
      const auto t3 = Clock::now();
      const double p1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double mv_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
      const double p2_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
      std::fprintf(stderr,
                   "[df-rij] mode=%s dmax=%.3e scale=%.3e pass1=%.2fms gemv=%.2fms pass2=%.2fms "
                   "total=%.2fms\n",
                   mode_label, max_delta_report, screening_scale, p1_ms, mv_ms, p2_ms,
                   p1_ms + mv_ms + p2_ms);
    }
    return potential;
  };

#ifdef __EMSCRIPTEN__
  const std::size_t min_rij_nbf = state.supports_exchange ? 64U : 128U;
  if (g_external_streamed_rij_callback && !runtime::cpu_resource_observation.active &&
      nbf >= min_rij_nbf && naux >= 256) {
    const auto exact_ctx = [&](const std::vector<double>& d,
                               std::vector<double>& out_j) noexcept -> bool {
      try {
        out_j = eval_direct(d, 1.0, "gpu-anchor", 1.0);
        return out_j.size() == matrix_elements;
      } catch (...) {
        return false;
      }
    };
    const ExternalRijExactAnchorEval exact_eval{
        [](const void* raw_ctx, const std::vector<double>& d, std::vector<double>& out_j) noexcept
            -> bool { return (*static_cast<const decltype(exact_ctx)*>(raw_ctx))(d, out_j); },
        &exact_ctx};
    std::vector<double> gpu_coulomb;
    if (g_external_streamed_rij_callback(state, total_density, exact_eval, gpu_coulomb) &&
        gpu_coulomb.size() == matrix_elements) {
      ++web_prof.rij_gpu_calls;
      return gpu_coulomb;
    }
  }
#endif

  // Full Incremental RI-J across mid-SCF and tail iterations:
  // - Mid-SCF (1e-3 < max_delta <= 0.35 * max_d): chains J[D] = J[D_ref] + J[D - D_ref]
  //   with per-shell-pair delta screening, refreshing the anchor exactly every
  //   kMaxIncrementalUpdates steps so accumulated FP drift stays < 1e-13 Ha.
  // - Convergence tail (max_delta <= 1e-3): once anchored cleanly (incremental_updates == 0),
  //   evaluates J[D] = J[D_ref] + J[D - D_ref] against the fixed exact anchor so FP64 noise
  //   scales as O(||D - D_ref||) (< 1e-15 Ha) and tight SCF convergence matches dense DF.
  constexpr double kTailAnchorMaxDelta = 1.0e-3;
  constexpr double kMidIncrementalRatio = 0.35;
  constexpr std::size_t kMaxIncrementalUpdates = 8;

  if (state.anchor_density.size() == matrix_elements &&
      state.anchor_coulomb.size() == matrix_elements) {
    double max_delta = 0.0;
    double max_density = 0.0;
    for (std::size_t i = 0; i < matrix_elements; ++i) {
      (void)core::update_finite_max_abs(max_delta, total_density[i] - state.anchor_density[i]);
      (void)core::update_finite_max_abs(max_density, total_density[i]);
    }
    if (std::isfinite(max_delta) && max_delta == 0.0) return state.anchor_coulomb;

    // Tight convergence tail: keep fixed exact anchor (refresh once if chained).
    if (incremental_enabled && max_delta <= kTailAnchorMaxDelta && state.incremental_updates == 0) {
      std::vector<double> delta_density(matrix_elements);
      for (std::size_t i = 0; i < matrix_elements; ++i) {
        delta_density[i] = total_density[i] - state.anchor_density[i];
      }
      // Tighten tail-inc screening by 100x over raw max_delta so Coulomb-metric
      // conditioning kappa(M) never pushes streamed-vs-dense energy drift near 1e-11 Ha.
      const double tail_scale = std::min(1.0, max_delta * 100.0);
      std::vector<double> result = eval_direct(delta_density, tail_scale, "tail-inc", max_delta);
      for (std::size_t i = 0; i < matrix_elements; ++i) {
        result[i] += state.anchor_coulomb[i];
      }
      return result;
    }

    // Mid-SCF incremental update: chain delta updates up to kMaxIncrementalUpdates.
    if (incremental_enabled && max_delta > kTailAnchorMaxDelta &&
        max_delta <= kMidIncrementalRatio * max_density &&
        state.incremental_updates < kMaxIncrementalUpdates) {
      std::vector<double> delta_density(matrix_elements);
      for (std::size_t i = 0; i < matrix_elements; ++i) {
        delta_density[i] = total_density[i] - state.anchor_density[i];
      }
      const double scale = std::min(1.0, max_delta * 10.0);
      std::vector<double> result = eval_direct(delta_density, scale, "mid-inc", max_delta);
      for (std::size_t i = 0; i < matrix_elements; ++i) {
        result[i] += state.anchor_coulomb[i];
      }
      state.anchor_density = total_density;
      state.anchor_coulomb = result;
      ++state.incremental_updates;
      return result;
    }
  }

  std::vector<double> result = eval_direct(total_density, 1.0, "full", 1.0);
  state.anchor_density = total_density;
  state.anchor_coulomb = result;
  state.incremental_updates = 0;
  return result;
}

#ifdef __EMSCRIPTEN__
std::vector<double> build_streamed_density_fitting_exchange(const StreamedCoulombDfScfState& state,
                                                            const std::vector<double>& density) {
  auto& web_prof = runtime::web_phase_profile::active();
  ++web_prof.rik_calls;
  runtime::web_phase_profile::ScopedTimer rik_build_timer(web_prof.rik_build_seconds);

  const std::size_t nbf = state.integrals.nbf;
  const std::size_t naux = state.integrals.naux;
  const std::size_t matrix_elements =
      checked_matrix_elements(nbf, "DF orbital dimension is invalid");
  validate_density(density, matrix_elements);
  if (state.metric_factor.dimension != naux ||
      state.metric_factor.inverse_square_root.size() != naux * naux) {
    throw std::invalid_argument("streamed DF metric factor is inconsistent");
  }

  // Exact bounded-RAM streamed FP64 CPU RI-K evaluator (used both as CPU fallback
  // when WebGPU is unavailable and as exact FP64 anchor for GPU Delta-FP32 polish).
  // Decomposes symmetric D = sum_r s_r u_r u_r^T (s_r in {+1, -1}) and streams
  // Cauchy-Schwarz screened 3-center chunks in <= 48 MiB W_raw blocks so WASM32
  // linear memory never explodes even on 33-56 atom Hybrid DFT on iOS Safari.
  const auto eval_cpu_streamed_k = [&](const std::vector<double>& d_mat,
                                       std::vector<double>& out_k) -> bool {
    out_k.assign(matrix_elements, 0.0);
    std::vector<double> d_sym(matrix_elements);
    double d_max = 0.0;
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t j = 0; j < nbf; ++j) {
        const double v = 0.5 * (d_mat[i * nbf + j] + d_mat[j * nbf + i]);
        d_sym[i * nbf + j] = v;
        (void)core::update_finite_max_abs(d_max, v);
      }
    }
    if (!std::isfinite(d_max)) return false;
    if (d_max == 0.0) return true;

    const auto eig = tensor::cpu_symmetric_eigen(std::move(d_sym), nbf, df_dense_plan(false));
    double max_eval = 0.0;
    if (!core::finite_max_abs(eig.values, max_eval)) return false;
    if (max_eval == 0.0) return true;
    const double cutoff = 1.0e-14 * max_eval;

    std::vector<std::size_t> pos_idx;
    std::vector<std::size_t> neg_idx;
    for (std::size_t p = 0; p < nbf; ++p) {
      if (eig.values[p] > cutoff)
        pos_idx.push_back(p);
      else if (eig.values[p] < -cutoff)
        neg_idx.push_back(p);
    }
    if (pos_idx.empty() && neg_idx.empty()) return true;

    const auto pair_list = integrals::collect_screened_df_pairs(state.integrals, 1.0e-12);
    if (pair_list.packed_ao_pairs.empty()) return true;

    const auto& root = state.metric_factor.inverse_square_root;
    // Keep W_raw / W_ortho <= 32 MiB each and tile per-thread GEMM stripes so
    // streamed RI-JK never triggers wasm32 OOM even on 33-atom Hybrid DFT on iOS Safari.
    constexpr std::size_t kMaxWBytes = 32ULL << 20;
    const std::size_t bytes_per_mode = naux * nbf * sizeof(double);
    const std::size_t max_blk_modes =
        std::max<std::size_t>(1, bytes_per_mode > 0 ? kMaxWBytes / bytes_per_mode : 1);
    const std::size_t max_chunk_floats = 3ULL * 1024ULL * 1024ULL;
    const auto plan = df_dense_plan(true);

    const auto accum_sign_group = [&](const std::vector<std::size_t>& mode_indices,
                                      double sign) -> bool {
      if (mode_indices.empty()) return true;
      for (std::size_t m0 = 0; m0 < mode_indices.size(); m0 += max_blk_modes) {
        const std::size_t blk = std::min(max_blk_modes, mode_indices.size() - m0);
        // u_blk is row-major (nbf x blk).
        std::vector<double> u_blk(nbf * blk);
        for (std::size_t r = 0; r < blk; ++r) {
          const std::size_t p = mode_indices[m0 + r];
          const double s = std::sqrt(std::abs(eig.values[p]));
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            u_blk[mu * blk + r] = eig.vectors[mu * nbf + p] * s;
          }
        }

        // w_raw[p, mu, r] has shape (naux x (nbf * blk)).
        std::vector<double> w_raw(naux * nbf * blk, 0.0);
        struct StreamCtx {
          std::size_t nbf;
          std::size_t naux;
          std::size_t blk;
          const std::uint32_t* pairs;
          const double* u_blk;
          double* w_raw;
        } ctx{nbf, naux, blk, pair_list.packed_ao_pairs.data(), u_blk.data(), w_raw.data()};

        const bool ok = integrals::stream_screened_df_three_center_ds(
            state.integrals, pair_list, max_chunk_floats,
            [](void* raw_ctx, std::size_t pair_offset, std::size_t pair_count,
               const float* chunk_ds_f32) noexcept -> bool {
              const auto* c = static_cast<const StreamCtx*>(raw_ctx);
              const std::size_t nb = c->nbf;
              const std::size_t na = c->naux;
              const std::size_t bk = c->blk;
              const std::size_t aux_stride = nb * bk;
              const unsigned workers = runtime::web_threads::worker_count(na);
              runtime::web_threads::run_parallel(workers, [&](unsigned tid, unsigned active) {
                const std::size_t p_beg = (na * tid) / active;
                const std::size_t p_end = (na * (tid + 1)) / active;
                for (std::size_t k = 0; k < pair_count; ++k) {
                  const std::uint32_t pk = c->pairs[pair_offset + k];
                  const std::size_t mu = pk >> 16;
                  const std::size_t nu = pk & 0xffffU;
                  const double* u_mu = c->u_blk + mu * bk;
                  const double* u_nu = c->u_blk + nu * bk;
                  const float* row = chunk_ds_f32 + 2 * k * na;
                  for (std::size_t p = p_beg; p < p_end; ++p) {
                    const double val =
                        static_cast<double>(row[2 * p]) + static_cast<double>(row[2 * p + 1]);
                    if (val == 0.0) continue;
                    double* dst_mu = c->w_raw + p * aux_stride + mu * bk;
                    for (std::size_t r = 0; r < bk; ++r) dst_mu[r] += val * u_nu[r];
                    if (mu != nu) {
                      double* dst_nu = c->w_raw + p * aux_stride + nu * bk;
                      for (std::size_t r = 0; r < bk; ++r) dst_nu[r] += val * u_mu[r];
                    }
                  }
                }
              });
              return true;
            },
            &ctx, 1.0e-12);
        if (!ok) return false;

        // Orthonormalize along auxiliary axis: w_ortho[q, (mu, r)] = sum_p R[p, q] * w_raw[p, (mu,
        // r)].
        const std::size_t cols = nbf * blk;
        std::vector<double> w_ortho(naux * cols, 0.0);
        const unsigned gemm_workers = runtime::web_threads::worker_count(naux);
        if (gemm_workers > 1U && naux >= 16) {
          runtime::web_threads::run_parallel(gemm_workers, [&](unsigned tid, unsigned active) {
            const std::size_t c_beg = (cols * tid) / active;
            const std::size_t c_end = (cols * (tid + 1)) / active;
            if (c_beg >= c_end) return;
            constexpr std::size_t kColTile = 64;
            const std::size_t max_tile = std::min(kColTile, c_end - c_beg);
            std::vector<double> in_slice(naux * max_tile);
            std::vector<double> out_slice(naux * max_tile, 0.0);
            for (std::size_t c0 = c_beg; c0 < c_end; c0 += kColTile) {
              const std::size_t c_cnt = std::min(kColTile, c_end - c0);
              for (std::size_t p = 0; p < naux; ++p) {
                std::copy_n(w_raw.data() + p * cols + c0, c_cnt, in_slice.data() + p * c_cnt);
              }
              tensor::cpu_gemm('T', 'N', naux, c_cnt, naux, root.data(), in_slice.data(),
                               out_slice.data(), 1.0, 0.0, plan);
              for (std::size_t q = 0; q < naux; ++q) {
                std::copy_n(out_slice.data() + q * c_cnt, c_cnt, w_ortho.data() + q * cols + c0);
              }
            }
          });
        } else {
          tensor::cpu_gemm('T', 'N', naux, cols, naux, root.data(), w_raw.data(), w_ortho.data(),
                           1.0, 0.0, df_dense_plan(false));
        }
        std::vector<double>().swap(w_raw);

        // Accumulate K += sign * sum_q W_q * W_q^T in parallel across q.
        const unsigned k_workers = runtime::web_threads::worker_count(naux);
        std::vector<std::vector<double>> local_k;
        if (k_workers > 1U)
          local_k.assign(k_workers - 1U, std::vector<double>(matrix_elements, 0.0));
        runtime::web_threads::run_parallel(k_workers, [&](unsigned tid, unsigned active) {
          const std::size_t q_beg = (naux * tid) / active;
          const std::size_t q_end = (naux * (tid + 1)) / active;
          double* target = (tid == 0) ? out_k.data() : local_k[tid - 1U].data();
          for (std::size_t q = q_beg; q < q_end; ++q) {
            const double* wq = w_ortho.data() + q * cols;
            tensor::cpu_gemm('N', 'T', nbf, nbf, blk, wq, wq, target, sign, 1.0, plan);
          }
        });
        for (const auto& lk : local_k) {
          for (std::size_t i = 0; i < matrix_elements; ++i) out_k[i] += lk[i];
        }
      }
      return true;
    };

    return accum_sign_group(pos_idx, 1.0) && accum_sign_group(neg_idx, -1.0);
  };

  if (g_external_streamed_rik_callback && !runtime::cpu_resource_observation.active && nbf >= 64 &&
      naux >= 128) {
    const auto exact_ctx = [&](const std::vector<double>& d,
                               std::vector<double>& out_k) noexcept -> bool {
      try {
        return eval_cpu_streamed_k(d, out_k) && out_k.size() == matrix_elements;
      } catch (...) {
        return false;
      }
    };
    const ExternalRikExactAnchorEval exact_eval{
        [](const void* raw_ctx, const std::vector<double>& d, std::vector<double>& out_k) noexcept
            -> bool { return (*static_cast<const decltype(exact_ctx)*>(raw_ctx))(d, out_k); },
        &exact_ctx};
    std::vector<double> gpu_exchange;
    if (g_external_streamed_rik_callback(state, density, exact_eval, gpu_exchange) &&
        gpu_exchange.size() == matrix_elements) {
      ++web_prof.rik_gpu_calls;
      return gpu_exchange;
    }
  }

  std::vector<double> exchange;
  if (!eval_cpu_streamed_k(density, exchange)) {
    throw std::runtime_error("streamed DF exchange contraction failed");
  }
  return exchange;
}
#endif

std::vector<double> build_streamed_pure_coulomb_df_weighted_derivative(
    const StreamedCoulombDfScfState& state, const std::vector<double>& total_density,
    double relative_threshold, double coulomb_coefficient) {
#ifdef __EMSCRIPTEN__
  runtime::web_phase_profile::ScopedTimer df_force_timer(
      runtime::web_phase_profile::active().df_force_seconds);
#endif
  if (!std::isfinite(coulomb_coefficient))
    throw std::invalid_argument("streamed DF gradient coefficient must be finite");
  const std::size_t nbf = state.integrals.nbf;
  const std::size_t naux = state.integrals.naux;
  const std::size_t ncoord = state.integrals.orbital_system.atoms.size() * 3U;
  validate_gradient_density(total_density, nbf,
                            "streamed DF weighted gradient density is inconsistent");
  if (coulomb_coefficient == 0.0) return std::vector<double>(ncoord, 0.0);

  const auto& root = state.metric_factor.inverse_square_root;
  // Exact raw_charge = A^T * D_tot via streamed Pass 1 (O(N_aux) RAM).
  const std::vector<double> raw_charge =
      integrals::streamed_df_coulomb_gamma(state.integrals, total_density);
  std::vector<double> charge(naux, 0.0);
  std::vector<double> gamma(naux, 0.0);
  if (naux >= 16 && tensor::cpu_dense_provider_available()) {
    const auto plan = df_dense_plan(false);
    tensor::cpu_gemv('T', naux, naux, root.data(), raw_charge.data(), charge.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemv('N', naux, naux, root.data(), charge.data(), gamma.data(), coulomb_coefficient,
                     0.0, plan);
  } else {
    for (std::size_t q = 0; q < naux; ++q) {
      double s = 0.0;
      for (std::size_t p = 0; p < naux; ++p) s += root[index(p, q, naux)] * raw_charge[p];
      charge[q] = s;
    }
    for (std::size_t s = 0; s < naux; ++s) {
      double acc = 0.0;
      for (std::size_t q = 0; q < naux; ++q) acc += root[index(s, q, naux)] * charge[q];
      gamma[s] = coulomb_coefficient * acc;
    }
  }
  std::vector<double> root_weights(naux * naux, 0.0);
  for (std::size_t a = 0; a < naux; ++a) {
    const double va = raw_charge[a];
    if (va == 0.0) continue;
    double* row = root_weights.data() + a * naux;
    for (std::size_t b = 0; b < naux; ++b) row[b] = va * (coulomb_coefficient * charge[b]);
  }
  const std::vector<double> metric_weights = density_fitting_metric_inverse_square_root_response(
      state.integrals.metric, root, root_weights, naux, relative_threshold);
  return integrals::contract_weighted_range_density_fitting_derivative_factored(
      state.integrals.orbital_system, state.integrals.auxiliary_system, metric_weights,
      total_density, gamma, 0.0);
}

DensityFittingRhfGradient build_density_fitting_rhf_gradient(
    const integrals::DensityFittingIntegralData& integrals, const std::vector<double>& density,
    double relative_threshold, JkCoefficients coefficients) {
  if (!std::isfinite(coefficients.coulomb) || !std::isfinite(coefficients.exchange))
    throw std::invalid_argument("DF gradient coefficients must be finite");
  validate_density_fitting_derivative_data(integrals);
  validate_gradient_density(density, integrals.nbf, "DF RHF gradient density is inconsistent");
  const auto weights =
      density_fitting_reverse_weights(integrals, {{&density, coefficients}}, relative_threshold);
  DensityFittingRhfGradient result;
  result.ncoord = integrals.ncoord;
  result.derivative.assign(integrals.ncoord, 0.0);
  result.forces.assign(integrals.ncoord, 0.0);
  const std::size_t metric_elements = integrals.naux * integrals.naux;
  const std::size_t three_center_elements = integrals.nbf * integrals.nbf * integrals.naux;
  for (std::size_t coordinate = 0; coordinate < integrals.ncoord; ++coordinate) {
    const double* metric_derivative =
        integrals.metric_derivative.data() + coordinate * metric_elements;
    const double* three_center_derivative =
        integrals.three_center_derivative.data() + coordinate * three_center_elements;
    result.derivative[coordinate] =
        std::inner_product(weights.metric.begin(), weights.metric.end(), metric_derivative, 0.0) +
        std::inner_product(weights.three_center.begin(), weights.three_center.end(),
                           three_center_derivative, 0.0);
    result.forces[coordinate] = -result.derivative[coordinate];
  }
  return result;
}

DensityFittingUhfGradient build_density_fitting_uhf_gradient(
    const integrals::DensityFittingIntegralData& integrals,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    double relative_threshold, JkCoefficients coefficients) {
  if (!std::isfinite(coefficients.coulomb) || !std::isfinite(coefficients.exchange))
    throw std::invalid_argument("DF gradient coefficients must be finite");
  validate_density_fitting_derivative_data(integrals);
  validate_gradient_density(alpha_density, integrals.nbf,
                            "DF UHF alpha gradient density is inconsistent");
  validate_gradient_density(beta_density, integrals.nbf,
                            "DF UHF beta gradient density is inconsistent");
  std::vector<double> total_density(alpha_density.size(), 0.0);
  for (std::size_t item = 0; item < total_density.size(); ++item) {
    total_density[item] = alpha_density[item] + beta_density[item];
  }
  const auto weights =
      density_fitting_reverse_weights(integrals,
                                      {{&total_density, {coefficients.coulomb, 0.0}},
                                       {&alpha_density, {0.0, coefficients.exchange}},
                                       {&beta_density, {0.0, coefficients.exchange}}},
                                      relative_threshold);

  DensityFittingUhfGradient result;
  result.ncoord = integrals.ncoord;
  result.derivative.assign(integrals.ncoord, 0.0);
  result.forces.assign(integrals.ncoord, 0.0);
  const std::size_t metric_elements = integrals.naux * integrals.naux;
  const std::size_t three_center_elements = integrals.nbf * integrals.nbf * integrals.naux;
  for (std::size_t coordinate = 0; coordinate < integrals.ncoord; ++coordinate) {
    const double* metric_derivative =
        integrals.metric_derivative.data() + coordinate * metric_elements;
    const double* three_center_derivative =
        integrals.three_center_derivative.data() + coordinate * three_center_elements;
    result.derivative[coordinate] =
        std::inner_product(weights.metric.begin(), weights.metric.end(), metric_derivative, 0.0) +
        std::inner_product(weights.three_center.begin(), weights.three_center.end(),
                           three_center_derivative, 0.0);
    result.forces[coordinate] = -result.derivative[coordinate];
  }
  return result;
}

DensityFittingRhfGradient build_density_fitting_rhf_weighted_gradient(
    const core::System& orbital_system, const core::System& auxiliary_system,
    const integrals::DensityFittingIntegralData& integrals, const std::vector<double>& density,
    double relative_threshold, JkCoefficients coefficients, double omega,
    const DensityFittingThreeCenter* precomputed) {
  validate_weighted_df_gradient_geometry(
      orbital_system, auxiliary_system, integrals, omega,
      "DF weighted RHF gradient geometry dimensions are inconsistent");
  if (!std::isfinite(coefficients.coulomb) || !std::isfinite(coefficients.exchange))
    throw std::invalid_argument("DF weighted gradient coefficients are invalid");
  DensityFittingRhfGradient result;
  result.ncoord = integrals.ncoord;
  if (coefficients.exchange == 0.0) {
    result.derivative = build_pure_coulomb_df_weighted_derivative(
        orbital_system, auxiliary_system, integrals, density, relative_threshold,
        coefficients.coulomb, omega);
  } else {
    const DensityFittingReverseWeights weights = density_fitting_reverse_weights(
        integrals, {{&density, coefficients}}, relative_threshold, precomputed);
    result.derivative = integrals::contract_weighted_range_density_fitting_derivative(
        orbital_system, auxiliary_system, weights.metric, weights.three_center, omega);
  }
  result.forces.resize(result.derivative.size());
  for (std::size_t coordinate = 0; coordinate < result.derivative.size(); ++coordinate)
    result.forces[coordinate] = -result.derivative[coordinate];
  return result;
}

DensityFittingUhfGradient build_density_fitting_uhf_weighted_gradient(
    const core::System& orbital_system, const core::System& auxiliary_system,
    const integrals::DensityFittingIntegralData& integrals,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    double relative_threshold, JkCoefficients coefficients, double omega,
    const DensityFittingThreeCenter* precomputed) {
  validate_weighted_df_gradient_geometry(
      orbital_system, auxiliary_system, integrals, omega,
      "DF weighted UHF gradient geometry dimensions are inconsistent");
  if (!std::isfinite(coefficients.coulomb) || !std::isfinite(coefficients.exchange))
    throw std::invalid_argument("DF weighted gradient coefficients are invalid");
  validate_gradient_density(alpha_density, integrals.nbf,
                            "DF UHF alpha weighted gradient density is inconsistent");
  validate_gradient_density(beta_density, integrals.nbf,
                            "DF UHF beta weighted gradient density is inconsistent");
  std::vector<double> total_density(alpha_density.size());
  for (std::size_t item = 0; item < total_density.size(); ++item)
    total_density[item] = alpha_density[item] + beta_density[item];
  DensityFittingUhfGradient result;
  result.ncoord = integrals.ncoord;
  if (coefficients.exchange == 0.0) {
    result.derivative = build_pure_coulomb_df_weighted_derivative(
        orbital_system, auxiliary_system, integrals, total_density, relative_threshold,
        coefficients.coulomb, omega);
  } else {
    const DensityFittingReverseWeights weights =
        density_fitting_reverse_weights(integrals,
                                        {{&total_density, {coefficients.coulomb, 0.0}},
                                         {&alpha_density, {0.0, coefficients.exchange}},
                                         {&beta_density, {0.0, coefficients.exchange}}},
                                        relative_threshold, precomputed);
    result.derivative = integrals::contract_weighted_range_density_fitting_derivative(
        orbital_system, auxiliary_system, weights.metric, weights.three_center, omega);
  }
  result.forces.resize(result.derivative.size());
  for (std::size_t coordinate = 0; coordinate < result.derivative.size(); ++coordinate)
    result.forces[coordinate] = -result.derivative[coordinate];
  return result;
}
void validate_one_electron_force_data(
    const integrals::IntegralData& one_electron,
    const integrals::DensityFittingIntegralData& density_fitting) {
  if (one_electron.nbf != density_fitting.nbf || one_electron.ncoord != density_fitting.ncoord) {
    throw std::invalid_argument("one-electron and DF force dimensions are inconsistent");
  }
  std::size_t matrix_elements = 0;
  if (!checked_multiply(one_electron.nbf, one_electron.nbf, matrix_elements)) {
    throw std::invalid_argument("one-electron force dimensions are invalid");
  }
  std::size_t derivative_elements = 0;
  if (!checked_multiply(one_electron.ncoord, matrix_elements, derivative_elements) ||
      one_electron.overlap_derivative.size() != derivative_elements ||
      one_electron.hcore_derivative.size() != derivative_elements ||
      one_electron.nuclear_repulsion_derivative.size() != one_electron.ncoord) {
    throw std::invalid_argument("one-electron derivative data dimensions are inconsistent");
  }
  require_finite(one_electron.overlap_derivative, "overlap derivative entries must be finite");
  require_finite(one_electron.hcore_derivative,
                 "core-Hamiltonian derivative entries must be finite");
  require_finite(one_electron.nuclear_repulsion_derivative,
                 "nuclear-repulsion derivative entries must be finite");
}

std::vector<double> build_density_fitting_rhf_forces(
    const integrals::IntegralData& one_electron,
    const integrals::DensityFittingIntegralData& density_fitting,
    const std::vector<double>& density, const std::vector<double>& weighted_density,
    double relative_threshold) {
  validate_one_electron_force_data(one_electron, density_fitting);
  validate_gradient_density(density, density_fitting.nbf, "DF RHF force density is inconsistent");
  validate_gradient_density(weighted_density, density_fitting.nbf,
                            "DF RHF weighted density is inconsistent");
  const DensityFittingRhfGradient two_electron =
      build_density_fitting_rhf_gradient(density_fitting, density, relative_threshold);
  const std::size_t matrix_elements = density_fitting.nbf * density_fitting.nbf;
  std::vector<double> forces(density_fitting.ncoord, 0.0);
  for (std::size_t coordinate = 0; coordinate < density_fitting.ncoord; ++coordinate) {
    const double* overlap_derivative =
        one_electron.overlap_derivative.data() + coordinate * matrix_elements;
    const double* hcore_derivative =
        one_electron.hcore_derivative.data() + coordinate * matrix_elements;
    double derivative =
        two_electron.derivative[coordinate] + one_electron.nuclear_repulsion_derivative[coordinate];
    for (std::size_t item = 0; item < matrix_elements; ++item) {
      derivative += density[item] * hcore_derivative[item] -
                    weighted_density[item] * overlap_derivative[item];
    }
    forces[coordinate] = -derivative;
  }
  return forces;
}

std::vector<double> build_density_fitting_uhf_forces(
    const integrals::IntegralData& one_electron,
    const integrals::DensityFittingIntegralData& density_fitting,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    const std::vector<double>& alpha_weighted_density,
    const std::vector<double>& beta_weighted_density, double relative_threshold) {
  validate_one_electron_force_data(one_electron, density_fitting);
  validate_gradient_density(alpha_density, density_fitting.nbf,
                            "DF UHF alpha force density is inconsistent");
  validate_gradient_density(beta_density, density_fitting.nbf,
                            "DF UHF beta force density is inconsistent");
  validate_gradient_density(alpha_weighted_density, density_fitting.nbf,
                            "DF UHF alpha weighted density is inconsistent");
  validate_gradient_density(beta_weighted_density, density_fitting.nbf,
                            "DF UHF beta weighted density is inconsistent");
  const DensityFittingUhfGradient two_electron = build_density_fitting_uhf_gradient(
      density_fitting, alpha_density, beta_density, relative_threshold);
  const std::size_t matrix_elements = density_fitting.nbf * density_fitting.nbf;
  std::vector<double> forces(density_fitting.ncoord, 0.0);
  for (std::size_t coordinate = 0; coordinate < density_fitting.ncoord; ++coordinate) {
    const double* overlap_derivative =
        one_electron.overlap_derivative.data() + coordinate * matrix_elements;
    const double* hcore_derivative =
        one_electron.hcore_derivative.data() + coordinate * matrix_elements;
    double derivative =
        two_electron.derivative[coordinate] + one_electron.nuclear_repulsion_derivative[coordinate];
    for (std::size_t item = 0; item < matrix_elements; ++item) {
      const double total_density = alpha_density[item] + beta_density[item];
      const double total_weighted = alpha_weighted_density[item] + beta_weighted_density[item];
      derivative +=
          total_density * hcore_derivative[item] - total_weighted * overlap_derivative[item];
    }
    forces[coordinate] = -derivative;
  }
  return forces;
}

static DensityFittingTilePlan plan_density_fitting_tiles_impl(
    std::size_t batch_size, std::size_t nbf, std::size_t naux, std::size_t occupied,
    std::size_t memory_budget_bytes, std::size_t fixed_device_bytes, bool generated_source,
    bool occupied_exchange, bool retain_values = true,
    std::optional<std::size_t> quoted_metric_workspace = std::nullopt) {
  if (batch_size == 0 || nbf == 0 || naux == 0 || occupied == 0) {
    throw std::invalid_argument("DF planner dimensions must all be positive");
  }
  std::size_t metric_elements = 0;
  std::size_t metric_bytes = 0;
  if (!checked_multiply(naux, naux, metric_elements) ||
      !checked_multiply(metric_elements, sizeof(double), metric_bytes)) {
    throw std::overflow_error("DF metric storage overflows size_t");
  }
  if (nbf == std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("DF AO-pair count overflows size_t");
  }
  std::size_t ao_pair_count = 0;
  if (!checked_multiply(nbf, nbf, ao_pair_count)) {
    throw std::overflow_error("DF AO-pair count overflows size_t");
  }
  DensityFittingTilePlan plan{
      // CUDA currently owns one persistent plan for the complete homogeneous
      // bucket, so batch tiling is deliberately disabled until execution can
      // submit independent sub-batches without changing result ordering.
      batch_size,
      std::min<std::size_t>(ao_pair_count, 8192),
      std::min<std::size_t>(naux, 128),
      std::min<std::size_t>(occupied, 32),
      0,
      false,
  };
  auto update_bytes = [&]() {
    plan.peak_workspace_bytes =
        workspace_bytes(plan.ao_pair_tile, plan.auxiliary_tile, batch_size, nbf, naux, metric_bytes,
                        fixed_device_bytes, generated_source, occupied_exchange,
                        plan.stores_full_three_center, quoted_metric_workspace);
  };
  // Full transformed storage is a latency policy only when its entire
  // contraction/setup/SCF allowance fits. Zero keeps the compatibility policy.
  if (memory_budget_bytes != 0) {
    plan.ao_pair_tile = ao_pair_count;
    // Generated B retention needs one full tensor plus three K panels. The
    // ordinary dense path caps interchangeable Q scratch at 128, but a
    // method-authorized occupied-RHF plan needs the complete Q extent so that
    // both SCF K and the exact raw-response owner can be reused. If that full
    // layout does not fit, the generated branch below finds the largest
    // bounded resident panel and the automatic wrapper drops the optional
    // factor reservation.
    plan.auxiliary_tile = generated_source && occupied_exchange ? naux
                          : generated_source                    ? std::min<std::size_t>(naux, 128)
                                                                : naux;
    plan.stores_full_three_center = generated_source;
    update_bytes();
    if (retain_values && plan.peak_workspace_bytes <= memory_budget_bytes) {
      plan.stores_full_three_center = true;
      return plan;
    }
    if (generated_source) {
      const auto retained_minimum =
          workspace_bytes(ao_pair_count, 1, batch_size, nbf, naux, metric_bytes, fixed_device_bytes,
                          true, occupied_exchange, true, quoted_metric_workspace);
      if (retain_values && retained_minimum <= memory_budget_bytes) {
        // All persistent/setup/SCF/source reservations are already charged.
        // Find the largest bounded resident Q that fits this same live set.
        std::size_t lower = 1, upper = plan.auxiliary_tile;
        while (lower < upper) {
          const auto middle = lower + (upper - lower + 1) / 2;
          const auto bytes = workspace_bytes(ao_pair_count, middle, batch_size, nbf, naux,
                                             metric_bytes, fixed_device_bytes, true,
                                             occupied_exchange, true, quoted_metric_workspace);
          if (bytes <= memory_budget_bytes)
            lower = middle;
          else
            upper = middle - 1;
        }
        plan.auxiliary_tile = lower;
        update_bytes();
        return plan;
      }
      plan.stores_full_three_center = false;
      // A streamed source owns four equally sized tile buffers. Everything
      // else in workspace_bytes is independent of their shape. Spend only the
      // remaining allowance on whole row/Q units, then minimize actual raw
      // regeneration instead of falling back to the fixed 8192/128 plateau.
      const auto minimum =
          workspace_bytes(nbf, 1, batch_size, nbf, naux, metric_bytes, fixed_device_bytes, true,
                          occupied_exchange, false, quoted_metric_workspace);
      if (minimum > memory_budget_bytes || (nbf == 1 && naux == 1))
        throw DensityFittingBudgetError();
      std::size_t all_row_auxiliaries = 0;
      if (!checked_multiply(nbf, naux, all_row_auxiliaries))
        throw std::overflow_error("DF panel dimensions overflow size_t");
      const auto row_auxiliaries =
          std::min(all_row_auxiliaries - 1,
                   1 + (memory_budget_bytes - minimum) / (4 * sizeof(double) * nbf));
      const auto panel = df_streamed_k_panel(nbf, naux, row_auxiliaries * nbf);
      plan.ao_pair_tile = panel.rows * nbf;
      plan.auxiliary_tile = panel.output_auxiliaries;
      update_bytes();
      if (!panel.rows || plan.peak_workspace_bytes > memory_budget_bytes)
        throw DensityFittingBudgetError();
      return plan;
    }
    plan.ao_pair_tile = std::min<std::size_t>(ao_pair_count, 8192);
    plan.auxiliary_tile = std::min<std::size_t>(naux, 128);
  }
  update_bytes();
  // A zero budget is the documented sentinel for the implementation's
  // default tile policy; only a positive budget requests shrinking.
  while (memory_budget_bytes != 0 && plan.peak_workspace_bytes > memory_budget_bytes) {
    const long double pair_cost = static_cast<long double>(plan.ao_pair_tile) * plan.auxiliary_tile;
    const long double occupied_cost =
        static_cast<long double>(plan.occupied_tile) * nbf * plan.auxiliary_tile;
    if (plan.ao_pair_tile > 1 && pair_cost >= occupied_cost) {
      plan.ao_pair_tile = (plan.ao_pair_tile + 1) / 2;
    } else if (plan.occupied_tile > 1) {
      plan.occupied_tile = (plan.occupied_tile + 1) / 2;
    } else if (plan.auxiliary_tile > 1) {
      plan.auxiliary_tile = (plan.auxiliary_tile + 1) / 2;
    } else if (plan.ao_pair_tile > 1) {
      plan.ao_pair_tile = (plan.ao_pair_tile + 1) / 2;
    } else {
      throw DensityFittingBudgetError();
    }
    update_bytes();
  }
  plan.stores_full_three_center = plan.batch_tile == batch_size &&
                                  plan.ao_pair_tile == ao_pair_count && plan.auxiliary_tile == naux;
  return plan;
}

DensityFittingTilePlan plan_streamed_density_fitting_tiles(std::size_t nbf, std::size_t naux,
                                                           std::size_t budget, std::size_t fixed) {
  if (!budget) throw DensityFittingBudgetError();
  return plan_density_fitting_tiles_impl(1, nbf, naux, nbf, budget, fixed, true, false, false);
}

DensityFittingTilePlan plan_quoted_streamed_density_fitting_tiles(
    std::size_t nbf, std::size_t naux, std::size_t budget, std::size_t fixed,
    std::size_t metric_workspace_bytes) {
  if (!budget) throw DensityFittingBudgetError();
  return plan_density_fitting_tiles_impl(1, nbf, naux, nbf, budget, fixed, true, false, false,
                                         metric_workspace_bytes);
}

/** Automatic factors are optional: retain dense residency when it fits, and
 * reserve streamed factors only when the compiler predicts less raw work. */
static DensityFittingTilePlan plan_dense_density_fitting_tiles(
    std::size_t batch, std::size_t nbf, std::size_t naux, std::size_t occupied, std::size_t budget,
    std::size_t fixed, bool generated_source, std::size_t automatic_rhf_rank,
    std::optional<std::size_t> metric_workspace = std::nullopt) {
  const bool automatic = df_occupied_exchange_auto_requested() &&
                         df_occupied_exchange_requested(nbf, naux, batch, automatic_rhf_rank);
  if (automatic) {
    try {
      auto plan = plan_density_fitting_tiles_impl(batch, nbf, naux, occupied, budget, fixed,
                                                  generated_source, true, true, metric_workspace);
      const auto ao_pair_count = nbf * nbf;
      // A retained B tensor with a bounded Q panel cannot consume the
      // automatic occupied owner. Keep the ordinary dense/source plan in that
      // case instead of charging SCF factor state that execution cannot use.
      if (plan.stores_full_three_center && plan.ao_pair_tile == ao_pair_count &&
          plan.auxiliary_tile == naux) {
        plan.automatic_rhf_rank = automatic_rhf_rank;
        return plan;
      }
      if (generated_source && !plan.stores_full_three_center) {
        const auto dense =
            plan_density_fitting_tiles_impl(batch, nbf, naux, occupied, budget, fixed,
                                            generated_source, false, true, metric_workspace);
        // Optional factor storage must not turn a retained dense tensor into
        // regeneration or increase the fallback's source passes when a mixed
        // seed cannot be factored exactly.
        const auto capacity = (plan.ao_pair_tile / nbf) * nbf * plan.auxiliary_tile;
        const auto dense_capacity = (dense.ao_pair_tile / nbf) * nbf * dense.auxiliary_tile;
        const auto fallback = df_streamed_k_panel(nbf, naux, capacity);
        const auto original = df_streamed_k_panel(nbf, naux, dense_capacity);
        if (!dense.stores_full_three_center &&
            static_cast<long double>(fallback.row_tiles) * fallback.output_tiles <=
                static_cast<long double>(original.row_tiles) * original.output_tiles &&
            df_projected_exchange_schedule(nbf, naux, automatic_rhf_rank, capacity,
                                           df_triangular_exchange_requested())
                .rows) {
          plan.automatic_rhf_rank = automatic_rhf_rank;
          return plan;
        }
      }
    } catch (const DensityFittingBudgetError&) {
      // Retry the original dense budget before reporting an infeasible job.
    }
  }
  return plan_density_fitting_tiles_impl(batch, nbf, naux, occupied, budget, fixed,
                                         generated_source, df_occupied_exchange_requested(), true,
                                         metric_workspace);
}

DensityFittingTilePlan plan_density_fitting_tiles(std::size_t batch, std::size_t nbf,
                                                  std::size_t naux, std::size_t occupied,
                                                  std::size_t budget, std::size_t fixed,
                                                  bool generated_source,
                                                  std::size_t automatic_rhf_rank) {
  return plan_dense_density_fitting_tiles(batch, nbf, naux, occupied, budget, fixed,
                                          generated_source, automatic_rhf_rank);
}

DensityFittingTilePlan plan_quoted_rhf_density_fitting_tiles(std::size_t nbf, std::size_t naux,
                                                             std::size_t occupied,
                                                             std::size_t budget, std::size_t fixed,
                                                             std::size_t automatic_rhf_rank,
                                                             std::size_t metric_workspace) {
  if (!budget) throw DensityFittingBudgetError();
  return plan_dense_density_fitting_tiles(1, nbf, naux, occupied, budget, fixed, true,
                                          automatic_rhf_rank, metric_workspace);
}

static DensityFittingTilePlan plan_packed_density_fitting_tiles_impl(
    std::size_t batch, std::size_t n, std::size_t a, std::size_t rank, std::size_t budget,
    std::size_t fixed_device_bytes, bool occupied_exchange, bool retain_raw) {
  // Validate the actual number of simultaneous immutable owners before any
  // shape arithmetic; the native allocator must use the same representation.
  (void)df_packed_value_capacity(batch, n, a, rank, 1, retain_raw);
  std::size_t matrix{}, metric_elements{}, metric_bytes{};
  if (!checked_multiply(n, n, matrix) || !checked_multiply(a, a, metric_elements) ||
      !checked_multiply(metric_elements, sizeof(double), metric_bytes) ||
      matrix > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      a > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error("packed DF dimensions exceed native indexing");
  const auto bytes = [&](std::size_t q) {
    const auto capacity = df_packed_value_capacity(batch, n, a, rank, q, retain_raw);
    const auto legacy = workspace_bytes(matrix, q, batch, n, a, metric_bytes, fixed_device_bytes,
                                        true, occupied_exchange, true);
    if (legacy == std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("packed DF fixed reservation overflows size_t");
    // Keep the same metric, library, AO, lazy SCF and final-state reservations;
    // replace only the representation's actual simultaneous tensor allocations.
    const long double dense = static_cast<long double>(batch) * matrix * a * sizeof(double) +
                              3.0L * matrix * q * sizeof(double);
    const long double packed =
        (retain_raw ? 2.0L : 1.0L) * capacity.factor_bytes + capacity.scratch_bytes;
    const long double total = static_cast<long double>(legacy) - dense + packed;
    if (total < 0 || total >= static_cast<long double>(std::numeric_limits<std::size_t>::max()))
      throw std::overflow_error("packed DF reservation overflows size_t");
    return static_cast<std::size_t>(total);
  };
  // Single-owner setup must fit one complete raw auxiliary pair before it
  // can whiten that pair into B; the retained raw owner has no such floor.
  const std::size_t minimum_q = retain_raw ? 1 : a / matrix + (a % matrix != 0);
  std::size_t q = std::max(minimum_q, std::min<std::size_t>(a, 128));
  if (budget && bytes(q) > budget) {
    if (bytes(minimum_q) > budget) throw DensityFittingBudgetError();
    std::size_t low = minimum_q, high = q;
    while (low < high) {
      const auto middle = low + (high - low + 1) / 2;
      if (bytes(middle) <= budget)
        low = middle;
      else
        high = middle - 1;
    }
    q = low;
  }
  return {batch,
          matrix,
          q,
          std::min<std::size_t>(rank, 32),
          bytes(q),
          true,
          {retain_raw ? DfPairStorage::SymmetricLower : DfPairStorage::SymmetricLowerSingle, rank}};
}

/** Packed U is independently requested storage; optional automatic SCF factors
 * may use it only if their additional charged capacity also fits. */
DensityFittingTilePlan plan_packed_density_fitting_tiles(std::size_t batch, std::size_t nbf,
                                                         std::size_t naux, std::size_t rank,
                                                         std::size_t budget, std::size_t fixed,
                                                         std::size_t automatic_rhf_rank,
                                                         bool retain_raw) {
  if (df_occupied_exchange_auto_requested() && automatic_rhf_rank <= rank &&
      df_occupied_exchange_requested(nbf, naux, batch, automatic_rhf_rank)) {
    try {
      auto plan = plan_packed_density_fitting_tiles_impl(batch, nbf, naux, rank, budget, fixed,
                                                         true, retain_raw);
      plan.automatic_rhf_rank = automatic_rhf_rank;
      return plan;
    } catch (const DensityFittingBudgetError&) {
      // Packing remains explicit; only the unused SCF reservation is dropped.
    }
  }
  try {
    return plan_packed_density_fitting_tiles_impl(batch, nbf, naux, rank, budget, fixed,
                                                  df_occupied_exchange_requested(), retain_raw);
  } catch (const DensityFittingBudgetError&) {
    if (retain_raw || !rank || !df_occupied_exchange_auto_requested()) throw;
    // A single fitted B may fit when a complete occupied U does not. Drop
    // only that optional SCF scratch: J/K remains exact via bounded panels.
    return plan_packed_density_fitting_tiles_impl(batch, nbf, naux, 0, budget, fixed, false, false);
  }
}

static std::size_t method_owned_df_response_floor(std::size_t nbf, std::size_t naux,
                                                  std::size_t restricted_rank,
                                                  std::size_t source_device_bytes) {
  const long double basis_count = nbf, auxiliary_count = naux, occupied_rank = restricted_rank;
  // The generated singleton response stages four metric matrices, density/AO
  // temporaries, two all-Q occupied projections, and a bounded 64-Q W panel.
  // It does not retain 3*Natoms copies of the complete derivative tensors.
  // Metadata has different packing from the value source; keep two copies and
  // a conservative fixed margin. Native response allocation still enforces
  // the resulting cap, including optional diagnostic allocations.
  return df_budget_ceiling(64.0L * 1024 * 1024 + 2.0L * source_device_bytes +
                           sizeof(double) *
                               (4.0L * auxiliary_count * auxiliary_count +
                                69.0L * basis_count * basis_count + 2.0L * auxiliary_count +
                                2.0L * auxiliary_count * occupied_rank * occupied_rank));
}

std::size_t method_owned_df_resident_capacity(std::size_t nbf, std::size_t naux,
                                              std::size_t restricted_rank,
                                              std::size_t source_device_bytes) {
  if (restricted_rank > nbf)
    throw std::invalid_argument("DF resident capacity rank exceeds the orbital dimension");
  // Zero is the planner's uncapped sizing query, not a fabricated live memory
  // envelope. Its normal panel covers at least the minimum resident B/U plan
  // sought by promotion's bisection, including optional-U fallback boundaries.
  const auto values = plan_packed_density_fitting_tiles(1, nbf, naux, restricted_rank, 0,
                                                        source_device_bytes, 0, false);
  const auto response =
      method_owned_df_response_floor(nbf, naux, restricted_rank, source_device_bytes);
  if (values.peak_workspace_bytes > std::numeric_limits<std::size_t>::max() - response)
    throw std::overflow_error("DF resident value/response capacity overflows size_t");
  return values.peak_workspace_bytes + response;
}

std::size_t method_owned_df_optional_value_capacity(const DfResolvedBudget& budget, std::size_t nbf,
                                                    std::size_t naux, std::size_t restricted_rank,
                                                    std::size_t source_device_bytes,
                                                    bool allow_zero_rank_coulomb) {
  if (!budget.feasible || !budget.live_resource || budget.requested_bytes ||
      budget.response_override_bytes || !budget.response_bytes ||
      (!restricted_rank && !allow_zero_rank_coulomb) || restricted_rank > nbf ||
      budget.observed_free_bytes <= budget.reserved_headroom_bytes)
    return budget.value_bytes;
  const auto ceiling =
      std::min(budget.observed_free_bytes - budget.reserved_headroom_bytes,
               method_owned_df_resident_capacity(nbf, naux, restricted_rank, source_device_bytes));
  return ceiling > budget.response_bytes
             ? std::max(budget.value_bytes, ceiling - budget.response_bytes)
             : budget.value_bytes;
}

DfResolvedBudget resolve_method_owned_df_resident_budget(const DfResolvedBudget& budget,
                                                         std::size_t nbf, std::size_t naux,
                                                         std::size_t restricted_rank,
                                                         std::size_t source_device_bytes,
                                                         bool allow_zero_rank_coulomb) {
  if (!budget.feasible || !budget.live_resource || budget.requested_bytes ||
      budget.response_override_bytes || !budget.response_bytes ||
      (!restricted_rank && !allow_zero_rank_coulomb) || restricted_rank > nbf)
    return budget;
  const auto response_floor =
      method_owned_df_response_floor(nbf, naux, restricted_rank, source_device_bytes);
  // Prefer the existing response margin. A rank-zero Coulomb consumer may
  // instead use its complete shape-derived response floor if that is what
  // admits a resident value owner within this unchanged total envelope.
  const auto preferred = std::max(response_floor, budget.total_bytes / 5);
  auto fallback = budget;
  for (const auto response : {preferred, response_floor}) {
    if (response != preferred && (restricted_rank || !allow_zero_rank_coulomb)) break;
    if (response >= budget.response_bytes || response >= budget.total_bytes) continue;
    const auto value = budget.total_bytes - response;
    try {
      const auto plan = plan_packed_density_fitting_tiles(1, nbf, naux, restricted_rank, value,
                                                          source_device_bytes, 0, false);
      auto result = budget;
      result.value_bytes = value;
      result.response_bytes = response;
      if (plan.value_storage.rank_capacity >= restricted_rank) return result;
      // The optional-U planner can return packed B with rank zero. Keep that
      // valid bounded fallback, but do not mistake it for the requested final
      // occupied projection: losing U multiplies downstream force work.
      fallback = result;
    } catch (const DensityFittingBudgetError&) {
      continue;
    }
  }
  // A geometry rebuild observes persistent CUDA modules and force arenas that
  // were absent from the first preparation. The generic fractional margin can
  // then drop packed B or its complete method-owned U and multiply later
  // value/force work. Borrow only the minimum authenticated resident allowance
  // from that fractional margin. The observed free bytes, absolute reserved
  // headroom, explicit caps and complete response floor remain hard bounds.
  if (budget.observed_free_bytes > budget.reserved_headroom_bytes) {
    const auto available = budget.observed_free_bytes - budget.reserved_headroom_bytes;
    if (available > response_floor && available > budget.total_bytes) {
      const auto fits = [&](std::size_t value) {
        try {
          const auto plan = plan_packed_density_fitting_tiles(1, nbf, naux, restricted_rank, value,
                                                              source_device_bytes, 0, false);
          return plan.value_storage.rank_capacity >= restricted_rank;
        } catch (const DensityFittingBudgetError&) {
          return false;
        }
      };
      auto upper = available - response_floor;
      if (fits(upper)) {
        // Reuse the actual planner rather than duplicating its allocation
        // formula. Complete B/U admission is monotone even when the planner
        // can drop optional U. Bisection charges the smallest sufficient value
        // allowance and performs no device work or allocation probes.
        std::size_t lower = 1;
        while (lower < upper) {
          const auto middle = lower + (upper - lower) / 2;
          if (fits(middle))
            upper = middle;
          else
            lower = middle + 1;
        }
        auto result = budget;
        result.value_bytes = upper;
        result.response_bytes = response_floor;
        result.total_bytes = upper + response_floor;
        return result;
      }
      // Two independent radial owners can leave room for B but not complete
      // occupied U. Retaining B still eliminates repeated physical integrals;
      // K and force response then use their existing bounded projection panels.
      // Preserve the requested-rank response floor and absolute headroom. Keep
      // the remaining value allowance available for optional prepared E rather
      // than forcing a minimum-size B whose raw source cannot be accelerated.
      if (restricted_rank) {
        try {
          const auto plan = plan_packed_density_fitting_tiles(1, nbf, naux, restricted_rank, upper,
                                                              source_device_bytes, 0, false);
          if (plan.stores_full_three_center) {
            auto result = budget;
            result.value_bytes = upper;
            result.response_bytes = response_floor;
            result.total_bytes = available;
            return result;
          }
        } catch (const DensityFittingBudgetError&) {
          // Neither resident representation fits; retain the streamed owner.
        }
      }
    }
  }
  return fallback;
}

DensityFittingTilePlan plan_requested_density_fitting_tiles(
    DfPairStorageRequest request, std::size_t batch, std::size_t nbf, std::size_t naux,
    std::size_t occupied, std::size_t packed_rank_capacity, std::size_t budget, std::size_t fixed,
    bool generated_source, std::size_t automatic_rhf_rank, bool allow_method_owned_packing) {
  const auto dense = [&] {
    return plan_density_fitting_tiles(batch, nbf, naux, occupied, budget, fixed, generated_source,
                                      automatic_rhf_rank);
  };
  const auto packed = [&](bool retain_raw) {
    if (!generated_source)
      throw std::invalid_argument("packed DF storage requires a physical generated source");
    return plan_packed_density_fitting_tiles(batch, nbf, naux, packed_rank_capacity, budget, fixed,
                                             automatic_rhf_rank, retain_raw);
  };

  switch (request) {
    case DfPairStorageRequest::Dense:
      return dense();
    case DfPairStorageRequest::SymmetricLower:
      return packed(true);
    case DfPairStorageRequest::SymmetricLowerSingle:
      return packed(false);
    case DfPairStorageRequest::Automatic:
      break;
  }

  // A method-authorized restricted owner also qualifies the capacity crossover
  // without inventing RHF SCF factors. This includes physical J-only methods
  // with rank zero; batch/UHF/arbitrary-density callers stay on the dense plan.
  if (!generated_source || batch != 1 || (!automatic_rhf_rank && !allow_method_owned_packing))
    return dense();

  try {
    auto dense_plan = dense();
    // A restricted Coulomb-only owner can contract the raw AO pairs and solve
    // the metric on a vector. Avoiding tensor whitening pays off sooner than
    // packing a fitted owner that must still serve occupied exchange.
    const bool coulomb_only =
        allow_method_owned_packing && !packed_rank_capacity && !automatic_rhf_rank;
    const auto resident_packing_bytes = coulomb_only ? (128ULL << 20) : (1ULL << 30);
    const bool large_resident_source =
        static_cast<long double>(nbf) * nbf * naux * sizeof(double) >= resident_packing_bytes;
    if (dense_plan.stores_full_three_center && !large_resident_source) return dense_plan;
    try {
      auto packed_plan = packed(false);
      // Never lose a complete occupied response lease just to save value bytes.
      // A capacity fallback may still choose its established bounded panels.
      if (packed_plan.stores_full_three_center &&
          (!dense_plan.stores_full_three_center ||
           packed_plan.value_storage.rank_capacity >= packed_rank_capacity))
        return packed_plan;
    } catch (const DensityFittingBudgetError&) {
      // The bounded dense/source plan remains the safe executable fallback.
    }
    return dense_plan;
  } catch (const DensityFittingBudgetError&) {
    // A packed owner can require less persistent storage than even the smallest
    // dense streamed tile. Give the qualified singleton-RHF representation one
    // chance before reporting the original resource failure.
    return packed(false);
  }
}

std::size_t density_fitting_scf_diis_device_bytes(std::size_t batch, std::size_t nbf,
                                                  unsigned history) noexcept {
  if (history < 2) return 0;
  const long double dimension = static_cast<long double>(history) + 1;
  const long double matrices = (4.0L * history + 6) * static_cast<long double>(nbf) * nbf;
  const long double bytes =
      static_cast<long double>(batch) *
      ((matrices + dimension * dimension + dimension) * sizeof(double) + 2 * sizeof(std::uint32_t));
  return bytes >= static_cast<long double>(std::numeric_limits<std::size_t>::max())
             ? std::numeric_limits<std::size_t>::max()
             : static_cast<std::size_t>(bytes);
}

std::size_t density_fitting_source_metadata_bytes(std::size_t batch, std::size_t atoms,
                                                  std::size_t shells, std::size_t cartesian_aos,
                                                  std::size_t primitives,
                                                  std::size_t transform_elements) {
  std::size_t bytes = 32;  // atom and three shell offset vectors' final entries
  const auto add = [&](std::size_t count, std::size_t width) {
    std::size_t product = 0;
    if (!checked_multiply(count, width, product) ||
        product > std::numeric_limits<std::size_t>::max() - bytes)
      throw std::overflow_error("DF source metadata overflows size_t");
    bytes += product;
  };
  add(batch, 8);
  add(atoms, 32);   // system/element indices and Cartesian positions
  add(shells, 29);  // center/angular values and three shell offset arrays
  add(cartesian_aos, 20 + 11 * molecule::kMaximumAoExpansionTerms);
  add(primitives, 16);
  // The v1 caller supplies the historical dense-transform element bound.
  // Keep that ABI conservative while also covering fixed-size sparse records
  // for very small Cartesian bases, where a record can exceed a dense row.
  // Public DF records reserve the auxiliary-g width even for s/p-only bases;
  // the normalized Cartesian metadata above retains the legacy three-term ABI.
  std::size_t dense_bytes = 0, sparse_bytes = 0;
  if (!checked_multiply(transform_elements, 8, dense_bytes) ||
      !checked_multiply(cartesian_aos,
                        sizeof(std::uint32_t) +
                            molecule::kMaximumAuxiliaryAoExpansionTerms *
                                (sizeof(std::int32_t) + sizeof(double)) +
                            alignof(double) - 1,
                        sparse_bytes))
    throw std::overflow_error("DF transform metadata overflows size_t");
  add(std::max(dense_bytes, sparse_bytes), 1);
  return bytes;
}

}  // namespace generativeqc::scf
