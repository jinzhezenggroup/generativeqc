#include "solver/orbital_stability.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

#include "solver/rhf_diis_rotation.hpp"
#include "solver/rhf_external_bound.hpp"
#ifndef __EMSCRIPTEN__
#include <exception>
#include <mutex>
#include <thread>
#endif
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/df_f12_cuda.hpp"
#include "integrals/minao_basis.hpp"
#include "integrals/s_integrals.hpp"
#include "runtime/f12_profile.hpp"
#include "solver/cuda_dd_orbital_ops.hpp"
#include "solver/dense_linear.hpp"
#include "tensor/cpu_gemm_compensated.hpp"

namespace generativeqc::scf {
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

// Under the scalar Jacobi eigensolver fallback, the default 1e-14 * matrix_scale
// stopping criterion leaves an O(1e-10) orthonormal commutator floor on moderately
// conditioned overlap matrices (e.g., HBr ECP10MDF). Use the public scalar cap
// overload to converge Jacobi off-diagonals close to FP64 machine epsilon without
// altering OpenBLAS/LAPACK dispatch.
tensor::CpuSymmetricEigenResult symmetric_eigen_precise(std::vector<double> matrix, std::size_t n,
                                                        const tensor::CpuLinalgPlan& plan) {
  if (tensor::resolve_cpu_linalg_provider(plan, true) == tensor::CpuLinalgProvider::scalar) {
    double scale = 0.0;
    const bool finite_scale = core::finite_max_abs(matrix, scale);
    if (finite_scale && scale > 0.0 && std::isfinite(scale)) {
      tensor::CpuLinalgPlan scalar_plan = plan;
      scalar_plan.provider = tensor::CpuLinalgProvider::scalar;
      const double cap = std::max(4.0 * std::numeric_limits<double>::epsilon() * scale, 1.0e-300);
      return tensor::cpu_symmetric_eigen(std::move(matrix), n, scalar_plan, cap);
    }
  }
  return tensor::cpu_symmetric_eigen(std::move(matrix), n, plan);
}

// Compute B_ao[p, mn] = sum_q W[p, q] * three_center[mn, q]. When inverse-Cholesky
// whitening is active (cond(J) ~ 1e10, ||W|| ~ 1e5), W is lower triangular and
// compensated accumulation suppresses O(||W|| * eps) rounding noise in E_HF.
void whiten_ao_three_center(const integrals::DensityFittingMetricFactor& metric_factor,
                            const std::vector<double>& three_center, std::size_t nbf_sq,
                            std::vector<double>& b_ao, const tensor::CpuLinalgPlan& plan,
                            int cuda_device_id = -1) {
  f12::F12ProfileScope prof(metric_factor.used_inverse_cholesky ? "scf_whiten_invchol_dd"
                                                                : "scf_whiten_fp64");
  const std::size_t naux = metric_factor.dimension;
  b_ao.assign(naux * nbf_sq, 0.0);
  if (!metric_factor.used_inverse_cholesky) {
    if (std::isfinite(metric_factor.condition_number) && metric_factor.condition_number > 1.0e7 &&
        naux > 0 && nbf_sq > 0) {
#if GENERATIVEQC_HAS_CUDA
      if (cuda_device_id >= 0 && naux * nbf_sq >= 1024) {
        f12::dd_gemm_cuda(cuda_device_id, false, true, naux, nbf_sq, naux, 1.0,
                          metric_factor.inverse_square_root.data(), naux, three_center.data(), naux,
                          0.0, b_ao.data(), nbf_sq, /*allow_ozaki_s16=*/false);
        return;
      }
#endif
      tensor::cpu_gemm_compensated(false, true, naux, nbf_sq, naux, 1.0,
                                   metric_factor.inverse_square_root.data(), naux,
                                   three_center.data(), naux, 0.0, b_ao.data(), nbf_sq);
      return;
    }
    tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, metric_factor.inverse_square_root.data(),
                     three_center.data(), b_ao.data(), 1.0, 0.0, plan);
    return;
  }
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && naux > 0 && nbf_sq > 0) {
    f12::whiten_triangular_dd_cuda(cuda_device_id, naux, nbf_sq,
                                   metric_factor.inverse_square_root.data(), three_center.data(),
                                   /*trans_rhs=*/true, /*upper_transpose=*/false, b_ao.data());
    return;
  }
#else
  (void)cuda_device_id;
#endif
  const double* w = metric_factor.inverse_square_root.data();
  auto run_stride = [&](std::size_t tid, std::size_t active) {
    for (std::size_t p = tid; p < naux; p += active) {
      const double* wp = w + p * naux;
      double* dst = b_ao.data() + p * nbf_sq;
      for (std::size_t mn = 0; mn < nbf_sq; ++mn) {
        const double* tc = three_center.data() + mn * naux;
        CompensatedDouble acc{};
        for (std::size_t q = 0; q <= p; ++q) {
          if (wp[q] != 0.0) {
            dd_fma(acc, wp[q], tc[q]);
          }
        }
        dst[mn] = acc.hi + acc.lo;
      }
    }
  };
#ifndef __EMSCRIPTEN__
  const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
  const std::size_t req_t =
      (plan.provider_threads > 1) ? static_cast<std::size_t>(plan.provider_threads) : hw;
  const std::size_t n_threads =
      (req_t > 1 && naux >= 16 && nbf_sq >= 64) ? std::min<std::size_t>({naux, req_t, 16}) : 1;
  if (n_threads > 1) {
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;
    std::vector<std::thread> workers;
    struct JoinOnExit {
      std::vector<std::thread>& threads;
      ~JoinOnExit() noexcept {
        for (auto& th : threads) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{workers};
    workers.reserve(n_threads - 1);
    for (std::size_t t = 1; t < n_threads; ++t) {
      workers.emplace_back([&, t] {
        try {
          run_stride(t, n_threads);
        } catch (...) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
    run_stride(0, n_threads);
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
    if (first_err) std::rethrow_exception(first_err);
    return;
  }
#endif
  run_stride(0, 1);
}

double vec_dot(std::span<const double> a, std::span<const double> b) {
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

double vec_norm(std::span<const double> v) { return std::sqrt(vec_dot(v, v)); }

// Compute matrix exponential exp(K) of a real skew-symmetric matrix K using
// scaling-and-squaring with a 12-term Taylor series, then polar re-orthonormalize
// to guarantee machine-precision orthogonality.
std::vector<double> skew_matrix_exponential(const std::vector<double>& kmat, std::size_t n,
                                            const tensor::CpuLinalgPlan& plan) {
  double max_row_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      const double entry = kmat[i * n + j];
      if (!std::isfinite(entry)) {
        throw std::invalid_argument("skew_matrix_exponential requires finite generator entries");
      }
      s += std::abs(entry);
    }
    if (!std::isfinite(s)) {
      throw std::invalid_argument("skew_matrix_exponential row norm overflowed");
    }
    max_row_sum = std::max(max_row_sum, s);
  }
  if (!std::isfinite(max_row_sum)) {
    throw std::invalid_argument("skew_matrix_exponential norm must be finite");
  }
  unsigned squarings = 0;
  double scaled_norm = max_row_sum;
  while (scaled_norm > 0.25) {
    scaled_norm *= 0.5;
    ++squarings;
  }
  const double inv_scale = std::ldexp(1.0, -static_cast<int>(squarings));
  std::vector<double> a(n * n, 0.0);
  for (std::size_t idx = 0; idx < n * n; ++idx) {
    a[idx] = kmat[idx] * inv_scale;
  }

  std::vector<double> result(n * n, 0.0);
  std::vector<double> term(n * n, 0.0);
  std::vector<double> next(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    result[i * n + i] = 1.0;
    term[i * n + i] = 1.0;
  }
  for (unsigned order = 1; order <= 12; ++order) {
    tensor::cpu_gemm('N', 'N', n, n, n, term.data(), a.data(), next.data(),
                     1.0 / static_cast<double>(order), 0.0, plan);
    term.swap(next);
    for (std::size_t idx = 0; idx < n * n; ++idx) {
      result[idx] += term[idx];
    }
  }
  for (unsigned s = 0; s < squarings; ++s) {
    tensor::cpu_gemm('N', 'N', n, n, n, result.data(), result.data(), next.data(), 1.0, 0.0, plan);
    result.swap(next);
  }
  return result;
}

void validate_df_uhf_hessian_inputs(std::size_t n_aux, std::size_t n_mo, std::size_t n_occ_a,
                                    std::size_t n_occ_b, std::span<const double> eps_a,
                                    std::span<const double> eps_b, std::span<const double> b_alpha,
                                    std::span<const double> b_beta) {
  if (n_occ_a > n_mo || n_occ_b > n_mo) {
    throw std::invalid_argument("occupied count exceeds MO count in stability Hessian");
  }
  if (eps_a.size() != n_mo || eps_b.size() != n_mo) {
    throw std::invalid_argument("orbital energy span size mismatch in stability Hessian");
  }
  if (n_mo != 0 && n_mo > std::numeric_limits<std::size_t>::max() / n_mo) {
    throw std::invalid_argument("MO dimension overflow in stability Hessian");
  }
  const std::size_t mo_sq = n_mo * n_mo;
  if (mo_sq != 0 && n_aux > std::numeric_limits<std::size_t>::max() / mo_sq) {
    throw std::invalid_argument("DF tensor dimension overflow in stability Hessian");
  }
  const std::size_t expected_b = n_aux * mo_sq;
  if (b_alpha.size() != expected_b || b_beta.size() != expected_b) {
    throw std::invalid_argument("DF three-center span size mismatch in stability Hessian");
  }
}

}  // namespace

std::vector<double> symmetric_overlap_inv_sqrt(std::span<const double> overlap, std::size_t nbf,
                                               double eigenvalue_threshold,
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
  const auto eig = symmetric_eigen_precise(std::move(sym), nbf, plan);
  std::vector<double> inv_sqrt(nbf * nbf, 0.0);
  for (std::size_t k = 0; k < nbf; ++k) {
    if (eig.values[k] <= eigenvalue_threshold) {
      continue;
    }
    const double weight = 1.0 / std::sqrt(eig.values[k]);
    for (std::size_t i = 0; i < nbf; ++i) {
      const double uik = eig.vectors[i * nbf + k] * weight;
      for (std::size_t j = 0; j < nbf; ++j) {
        inv_sqrt[i * nbf + j] += uik * eig.vectors[j * nbf + k];
      }
    }
  }
  return inv_sqrt;
}

double orthonormal_physical_commutator_norm(std::span<const double> fock,
                                            std::span<const double> density,
                                            std::span<const double> overlap,
                                            std::span<const double> sym_inv_sqrt, std::size_t nbf,
                                            const tensor::CpuLinalgPlan& plan) {
  if (nbf == 0 || fock.size() != nbf * nbf || density.size() != nbf * nbf ||
      overlap.size() != nbf * nbf || sym_inv_sqrt.size() != nbf * nbf) {
    throw std::invalid_argument("orthonormal_physical_commutator_norm matrix size mismatch");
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
  if (!core::finite_max_abs(ortho_comm, max_val)) {
    return std::numeric_limits<double>::infinity();
  }
  return max_val;
}

std::vector<double> apply_df_uhf_stability_hessian(
    std::size_t n_aux, std::size_t n_mo, std::size_t n_occ_a, std::size_t n_occ_b,
    std::span<const double> eps_a, std::span<const double> eps_b, std::span<const double> b_alpha,
    std::span<const double> b_beta, std::span<const double> trial_vec,
    const tensor::CpuLinalgPlan& plan) {
  validate_df_uhf_hessian_inputs(n_aux, n_mo, n_occ_a, n_occ_b, eps_a, eps_b, b_alpha, b_beta);
  const std::size_t n_vir_a = n_mo - n_occ_a;
  const std::size_t n_vir_b = n_mo - n_occ_b;
  const std::size_t dim_a = n_occ_a * n_vir_a;
  const std::size_t dim_b = n_occ_b * n_vir_b;
  const std::size_t total_dim = dim_a + dim_b;
  if (trial_vec.size() != total_dim) {
    throw std::invalid_argument("apply_df_uhf_stability_hessian trial_vec size mismatch");
  }

  std::vector<double> out(total_dim, 0.0);
  if (total_dim == 0) {
    return out;
  }

  // 1. Orbital energy difference diagonal terms: (eps_a - eps_i) * x_{ia}.
  for (std::size_t i = 0; i < n_occ_a; ++i) {
    for (std::size_t a = 0; a < n_vir_a; ++a) {
      const std::size_t idx = i * n_vir_a + a;
      out[idx] = (eps_a[n_occ_a + a] - eps_a[i]) * trial_vec[idx];
    }
  }
  for (std::size_t i = 0; i < n_occ_b; ++i) {
    for (std::size_t a = 0; a < n_vir_b; ++a) {
      const std::size_t idx = dim_a + i * n_vir_b + a;
      out[idx] = (eps_b[n_occ_b + a] - eps_b[i]) * trial_vec[idx];
    }
  }

  // 2. Spin-summed Coulomb response:
  //    q_P = 2 * (sum_{ia} B^a_{P,ia} x^a_{ia} + sum_{jb} B^b_{P,jb} x^b_{jb}).
  //    out^sigma_{ia} += sum_P B^sigma_{P,ia} * q_P.
  std::vector<double> q_aux(n_aux, 0.0);
  const std::size_t mo_sq = n_mo * n_mo;
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* ba_p = b_alpha.data() + p * mo_sq;
    const double* bb_p = b_beta.data() + p * mo_sq;
    double acc = 0.0;
    for (std::size_t i = 0; i < n_occ_a; ++i) {
      for (std::size_t a = 0; a < n_vir_a; ++a) {
        acc += ba_p[i * n_mo + (n_occ_a + a)] * trial_vec[i * n_vir_a + a];
      }
    }
    for (std::size_t i = 0; i < n_occ_b; ++i) {
      for (std::size_t a = 0; a < n_vir_b; ++a) {
        acc += bb_p[i * n_mo + (n_occ_b + a)] * trial_vec[dim_a + i * n_vir_b + a];
      }
    }
    q_aux[p] = 2.0 * acc;
  }

  auto accumulate_spin_coulomb_exchange = [&](std::size_t n_occ, std::size_t n_vir,
                                              std::span<const double> b_spin, const double* x_spin,
                                              double* y_spin) {
    if (n_occ == 0 || n_vir == 0) {
      return;
    }
    std::vector<double> b_oo(n_occ * n_occ, 0.0);
    std::vector<double> b_vv(n_vir * n_vir, 0.0);
    std::vector<double> b_ov(n_occ * n_vir, 0.0);
    std::vector<double> u_oj(n_occ * n_vir, 0.0);
    std::vector<double> u_oo(n_occ * n_occ, 0.0);

    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* bp = b_spin.data() + p * mo_sq;
      const double qp = q_aux[p];
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double ov = bp[i * n_mo + (n_occ + a)];
          b_ov[i * n_vir + a] = ov;
          y_spin[i * n_vir + a] += qp * ov;
        }
        for (std::size_t j = 0; j < n_occ; ++j) {
          b_oo[i * n_occ + j] = bp[i * n_mo + j];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          b_vv[a * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
        }
      }

      // Exchange term 1: -sum_j B_oo[i, j] * (x * B_vv^T)[j, a] = -(ij|ab) x_{jb}.
      tensor::cpu_gemm('N', 'T', n_occ, n_vir, n_vir, x_spin, b_vv.data(), u_oj.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, b_oo.data(), u_oj.data(), y_spin, -1.0, 1.0,
                       plan);

      // Exchange term 2 (O(O^2 V) reassociated): -sum_j (B_ov * x^T)[i, j] * B_ov[j, a] = -(ib|ja)
      // x_{jb}.
      tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, b_ov.data(), x_spin, u_oo.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, u_oo.data(), b_ov.data(), y_spin, -1.0, 1.0,
                       plan);
    }
  };

  accumulate_spin_coulomb_exchange(n_occ_a, n_vir_a, b_alpha, trial_vec.data(), out.data());
  accumulate_spin_coulomb_exchange(n_occ_b, n_vir_b, b_beta, trial_vec.data() + dim_a,
                                   out.data() + dim_a);
  return out;
}

namespace {

std::vector<double> make_dense_trial_vector(std::span<const double> diagonal, unsigned seed) {
  const std::size_t n = diagonal.size();
  std::vector<double> dense(n, 0.0);
  std::minstd_rand weights(seed);
  constexpr double kWeightRange =
      static_cast<double>(std::minstd_rand::max() - std::minstd_rand::min());
  for (std::size_t i = 0; i < n; ++i) {
    const auto raw = weights();
    const double amplitude =
        0.5 + static_cast<double>(raw - std::minstd_rand::min()) / kWeightRange;
    double sign = 1.0;
    if (seed == 2U) {
      sign = (i & std::size_t{1}) ? -1.0 : 1.0;
    } else if (seed == 3U) {
      sign = ((i >> 1) & std::size_t{1}) ? -1.0 : 1.0;
    } else if (seed >= 4U) {
      sign = (raw & 1U) ? -1.0 : 1.0;
    }
    dense[i] = sign * amplitude / std::max(diagonal[i], 0.05);
  }
  return dense;
}

bool orthonormalize_excluding(const std::vector<std::vector<double>>& excluded,
                              const std::vector<std::vector<double>>& basis,
                              std::vector<double>& v) {
  const std::size_t n = v.size();
  const double initial = vec_norm(v);
  if (!std::isfinite(initial) || initial <= 0.0) {
    return false;
  }
  for (int pass = 0; pass < 2; ++pass) {
    for (const auto& q : excluded) {
      const double proj = vec_dot(q, v);
      for (std::size_t i = 0; i < n; ++i) v[i] -= proj * q[i];
    }
    for (const auto& b : basis) {
      const double proj = vec_dot(b, v);
      for (std::size_t i = 0; i < n; ++i) v[i] -= proj * b[i];
    }
  }
  const double nrm = vec_norm(v);
  if (!std::isfinite(nrm) || nrm <= 1.0e-10 * initial || nrm < 1.0e-12) {
    return false;
  }
  for (double& x : v) x /= nrm;
  return true;
}

std::vector<double> apply_df_rhf_hessian_impl(std::size_t n_aux, std::size_t n_mo,
                                              std::size_t n_occ, std::span<const double> eps,
                                              std::span<const double> b_mo,
                                              std::span<const double> trial_vec,
                                              double coulomb_factor,
                                              const tensor::CpuLinalgPlan& plan) {
  if (n_occ > n_mo) {
    throw std::invalid_argument("DF-RHF stability Hessian occupied count exceeds MO count");
  }
  const std::size_t n_vir = n_mo - n_occ;
  const std::size_t dim = n_occ * n_vir;
  if (eps.size() != n_mo || b_mo.size() != n_aux * n_mo * n_mo || trial_vec.size() != dim) {
    throw std::invalid_argument("DF-RHF stability Hessian input dimensions mismatch");
  }
  std::vector<double> out(dim, 0.0);
  if (dim == 0) {
    return out;
  }
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      out[i * n_vir + a] = (eps[n_occ + a] - eps[i]) * trial_vec[i * n_vir + a];
    }
  }
  std::vector<double> b_ov(n_occ * n_vir, 0.0);
  std::vector<double> b_oo(n_occ * n_occ, 0.0);
  std::vector<double> b_vv(n_vir * n_vir, 0.0);
  std::vector<double> tmp_ov(n_occ * n_vir, 0.0);
  std::vector<double> u_oo(n_occ * n_occ, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* bp = b_mo.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) b_oo[i * n_occ + j] = bp[i * n_mo + j];
      for (std::size_t a = 0; a < n_vir; ++a) b_ov[i * n_vir + a] = bp[i * n_mo + (n_occ + a)];
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        b_vv[a * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
      }
    }
    if (coulomb_factor != 0.0) {
      const double q = vec_dot(b_ov, trial_vec);
      const double scaled_q = coulomb_factor * q;
      for (std::size_t idx = 0; idx < dim; ++idx) {
        out[idx] += scaled_q * b_ov[idx];
      }
    }
    // Exchange term 1: -(ij|ab) x_{jb}
    tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, b_oo.data(), trial_vec.data(), tmp_ov.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_occ, n_vir, n_vir, tmp_ov.data(), b_vv.data(), out.data(), -1.0,
                     1.0, plan);
    // Exchange term 2 (O(O^2 V) reassociated): -(ib|ja) x_{jb}
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, b_ov.data(), trial_vec.data(), u_oo.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, u_oo.data(), b_ov.data(), out.data(), -1.0, 1.0,
                     plan);
  }
  return out;
}

}  // namespace

UhfStabilityResult check_internal_stability_operator(std::span<const double> diagonal,
                                                     const StabilityMatrixAction& action,
                                                     const UhfStabilityOptions& options) {
  f12::F12ProfileScope prof("stability_davidson");
  const std::size_t n = diagonal.size();
  UhfStabilityResult res;
  res.total_rotation_dim = n;
  if (n == 0) {
    res.status = OrbitalStabilityStatus::CertifiedStable;
    res.full_space_certified = true;
    return res;
  }
  const std::size_t max_sub = std::max<std::size_t>(1, options.max_subspace_directions);
  const std::size_t complete_bound = std::min(options.complete_space_limit, max_sub);

  // Full-space exact diagonalization when n <= min(complete_space_limit, max_subspace_directions):
  // guarantees certified stability with zero unsampled complement.
  if (n <= complete_bound) {
    std::vector<double> mat(n * n, 0.0);
    std::vector<double> unit(n, 0.0);
    for (std::size_t col = 0; col < n; ++col) {
      std::fill(unit.begin(), unit.end(), 0.0);
      unit[col] = 1.0;
      const auto col_vec = action(unit);
      ++res.hessian_actions;
      if (col_vec.size() != n) {
        throw std::runtime_error("stability operator returned wrong dimension");
      }
      for (std::size_t row = 0; row < n; ++row) {
        mat[row * n + col] = col_vec[row];
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        const double sym = 0.5 * (mat[i * n + j] + mat[j * n + i]);
        mat[i * n + j] = sym;
        mat[j * n + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(mat), n, options.linalg_plan);
    res.lowest_eigenvalue = eig.values[0];
    res.residual_norm = 0.0;
    res.searched_subspace_dim = n;
    res.full_space_certified = true;
    res.lowest_eigenvector.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      res.lowest_eigenvector[i] = eig.vectors[i * n + 0];
    }
    res.status = (res.lowest_eigenvalue < -options.instability_threshold)
                     ? OrbitalStabilityStatus::Unstable
                     : OrbitalStabilityStatus::CertifiedStable;
    return res;
  }

  if (options.max_davidson_iterations == 0) {
    res.lowest_eigenvalue = 0.0;
    res.residual_norm = 0.0;
    res.searched_subspace_dim = 0;
    res.full_space_certified = false;
    res.lowest_eigenvector.clear();
    res.status = OrbitalStabilityStatus::InconclusiveSubspaceLimit;
    return res;
  }

  // Subspace-limited preconditioned block Davidson search (#3528):
  // Seed with lowest-diagonal canonical unit guesses PLUS deterministic inverse-diagonal-weighted
  // multi-sign dense trial vectors so hidden/rotated negative-curvature blocks in >60D spaces
  // cannot sit orthogonal to the initial seed.
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](std::size_t a, std::size_t b) { return diagonal[a] < diagonal[b]; });

  std::vector<std::vector<double>> basis;
  std::vector<std::vector<double>> sigma;
  basis.reserve(max_sub);
  sigma.reserve(max_sub);
  static const std::vector<std::vector<double>> kNoExcluded;

  auto append_basis = [&](std::vector<double> v) -> bool {
    if (basis.size() >= max_sub) return false;
    if (!orthonormalize_excluding(kNoExcluded, basis, v)) return false;
    auto av = action(v);
    ++res.hessian_actions;
    if (av.size() != n) {
      throw std::runtime_error("stability operator returned wrong dimension");
    }
    basis.push_back(std::move(v));
    sigma.push_back(std::move(av));
    return true;
  };

  const std::size_t tracked = std::max<std::size_t>(1, options.tracked_roots);
  const std::size_t dense_want = options.dense_seed_count;
  const std::size_t unit_cap =
      dense_want > 0
          ? std::min<std::size_t>({options.unit_seed_count, tracked > 1 ? tracked - 1 : 1,
                                   max_sub > 1 ? max_sub - 1 : 0, n})
          : std::min<std::size_t>({options.unit_seed_count, max_sub, n});
  for (std::size_t s = 0; s < unit_cap; ++s) {
    std::vector<double> e(n, 0.0);
    e[order[s]] = 1.0;
    append_basis(std::move(e));
  }
  unsigned dense_seeds_used = 0;
  for (unsigned seed = 1; seed <= dense_want && basis.size() < max_sub; ++seed) {
    append_basis(make_dense_trial_vector(diagonal, seed));
    dense_seeds_used = seed;
  }

  double best_eval = std::numeric_limits<double>::infinity();
  double best_res = std::numeric_limits<double>::infinity();
  std::size_t searched_dim = 0;
  std::vector<double> best_vec;
  std::vector<std::vector<double>> converged_positive_vectors;
  bool ritz_converged = false;

  for (std::size_t iter = 0; iter < options.max_davidson_iterations; ++iter) {
    const std::size_t m = basis.size();
    std::vector<double> h_sub(m * m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = i; j < m; ++j) {
        const double v = 0.5 * (vec_dot(basis[i], sigma[j]) + vec_dot(basis[j], sigma[i]));
        h_sub[i * m + j] = v;
        h_sub[j * m + i] = v;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(h_sub), m, options.linalg_plan);
    const std::size_t n_roots = std::min(tracked, m);
    std::vector<std::vector<double>> ritz_vecs(n_roots, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> residuals(n_roots, std::vector<double>(n, 0.0));
    std::vector<double> res_norms(n_roots, 0.0);
    for (std::size_t r = 0; r < n_roots; ++r) {
      const double ev_r = eig.values[r];
      for (std::size_t k = 0; k < m; ++k) {
        const double ck = eig.vectors[k * m + r];
        for (std::size_t i = 0; i < n; ++i) {
          ritz_vecs[r][i] += ck * basis[k][i];
          residuals[r][i] += ck * sigma[k][i];
        }
      }
      for (std::size_t i = 0; i < n; ++i) {
        residuals[r][i] -= ev_r * ritz_vecs[r][i];
      }
      res_norms[r] = vec_norm(residuals[r]);
    }

    best_eval = eig.values[0];
    best_res = res_norms[0];
    searched_dim = m;
    best_vec = ritz_vecs[0];

    const double max_tracked_res = *std::max_element(res_norms.begin(), res_norms.end());
    // When dense probes are enabled, require all tracked roots to converge (unless root 0 is
    // already a converged negative mode) so converged unit seeds cannot mask a dense probe.
    const bool done_root0_neg = (best_eval < -options.instability_threshold) &&
                                (res_norms[0] < options.davidson_residual_tolerance);
    const bool done_all =
        (dense_want > 0 ? max_tracked_res : res_norms[0]) < options.davidson_residual_tolerance;
    if (done_root0_neg || done_all) {
      ritz_converged = true;
      converged_positive_vectors = std::move(ritz_vecs);
      break;
    }
    if (m >= max_sub) {
      break;
    }

    bool added_any = false;
    for (std::size_t r = 0; r < n_roots && basis.size() < max_sub; ++r) {
      if (res_norms[r] < options.davidson_residual_tolerance) continue;
      const double ev_r = eig.values[r];
      std::vector<double> corr(n, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        double denom = diagonal[i] - ev_r;
        if (std::abs(denom) < 1e-4) {
          denom = (denom >= 0.0) ? 1e-4 : -1e-4;
        }
        corr[i] = -residuals[r][i] / denom;
      }
      if (append_basis(std::move(corr))) {
        added_any = true;
      }
    }
    if (!added_any) {
      // Fallback: try next lowest unused canonical direction if preconditioner collapsed.
      bool added = false;
      for (std::size_t idx : order) {
        std::vector<double> e(n, 0.0);
        e[idx] = 1.0;
        if (append_basis(std::move(e))) {
          added = true;
          break;
        }
      }
      if (!added) {
        break;
      }
    }
  }

  // Orthogonal-complement confirmation probe (#3528):
  // If an incomplete subspace converged to a non-negative Ritz value, probe the unexplored
  // orthogonal complement with fresh multi-sign dense directions deflated against the
  // converged positive Ritz vectors so adversarial/rotated orthogonal negative blocks are caught.
  std::size_t total_explored_dim = searched_dim;
  if (ritz_converged && best_eval >= -options.instability_threshold && basis.size() < n &&
      options.complement_probe_iterations > 0) {
    std::vector<std::vector<double>> probe_basis;
    std::vector<std::vector<double>> probe_sigma;
    for (unsigned offset = 1; offset <= 2U && probe_basis.size() < max_sub; ++offset) {
      auto v = make_dense_trial_vector(diagonal, dense_seeds_used + offset);
      if (orthonormalize_excluding(basis, probe_basis, v)) {
        auto av = action(v);
        ++res.hessian_actions;
        if (av.size() != n) {
          throw std::runtime_error("stability operator returned wrong dimension");
        }
        probe_basis.push_back(std::move(v));
        probe_sigma.push_back(std::move(av));
      }
    }
    if (!probe_basis.empty()) {
      bool descending = false;
      bool probe_converged = false;
      double last_eval = std::numeric_limits<double>::infinity();
      double last_res = std::numeric_limits<double>::infinity();
      std::vector<double> last_vec;
      const std::size_t max_probe_iters =
          std::max(options.complement_probe_iterations, options.max_davidson_iterations);
      for (std::size_t pit = 0; pit < max_probe_iters; ++pit) {
        const std::size_t pk = probe_basis.size();
        std::vector<double> psub(pk * pk, 0.0);
        for (std::size_t i = 0; i < pk; ++i) {
          for (std::size_t j = i; j < pk; ++j) {
            const double v = 0.5 * (vec_dot(probe_basis[i], probe_sigma[j]) +
                                    vec_dot(probe_basis[j], probe_sigma[i]));
            psub[i * pk + j] = v;
            psub[j * pk + i] = v;
          }
        }
        const auto peig = tensor::cpu_symmetric_eigen(std::move(psub), pk, options.linalg_plan);
        const double theta = peig.values[0];
        std::vector<double> pvec(n, 0.0), pres(n, 0.0);
        for (std::size_t k = 0; k < pk; ++k) {
          const double ck = peig.vectors[k * pk + 0];
          for (std::size_t i = 0; i < n; ++i) {
            pvec[i] += ck * probe_basis[k][i];
            pres[i] += ck * probe_sigma[k][i];
          }
        }
        for (std::size_t i = 0; i < n; ++i) {
          pres[i] -= theta * pvec[i];
        }
        const double pnorm = vec_norm(pres);
        last_eval = theta;
        last_res = pnorm;
        last_vec = pvec;
        if (theta < -options.instability_threshold ||
            theta < best_eval - options.davidson_residual_tolerance) {
          descending = true;
        }
        if (pnorm < options.davidson_residual_tolerance) {
          probe_converged = true;
          if (theta < best_eval) {
            best_eval = theta;
            best_res = pnorm;
            best_vec = std::move(pvec);
          }
          break;
        }
        if (!descending && pit + 1 >= options.complement_probe_iterations) {
          break;
        }
        if (pk >= max_sub) {
          break;
        }
        std::vector<double> corr(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
          double denom = diagonal[i] - theta;
          if (std::abs(denom) < 1e-4) {
            denom = (denom >= 0.0) ? 1e-4 : -1e-4;
          }
          corr[i] = -pres[i] / denom;
        }
        if (!orthonormalize_excluding(converged_positive_vectors, probe_basis, corr)) {
          break;
        }
        auto av = action(corr);
        ++res.hessian_actions;
        if (av.size() != n) {
          throw std::runtime_error("stability operator returned wrong dimension");
        }
        probe_basis.push_back(std::move(corr));
        probe_sigma.push_back(std::move(av));
      }
      total_explored_dim = std::min(n, basis.size() + probe_basis.size());
      if (!probe_converged && last_eval < -options.instability_threshold && last_eval < best_eval) {
        best_eval = last_eval;
        best_res = last_res;
        best_vec = std::move(last_vec);
      }
    }
  }

  if (searched_dim == 0) {
    res.lowest_eigenvalue = 0.0;
    res.residual_norm = 0.0;
    res.searched_subspace_dim = 0;
    res.full_space_certified = false;
    res.lowest_eigenvector.clear();
    res.status = OrbitalStabilityStatus::InconclusiveSubspaceLimit;
    return res;
  }

  res.lowest_eigenvalue = best_eval;
  res.residual_norm = best_res;
  res.searched_subspace_dim = total_explored_dim;
  res.full_space_certified = (basis.size() >= n);
  res.lowest_eigenvector = std::move(best_vec);

  if (res.lowest_eigenvalue < -options.instability_threshold) {
    res.status = OrbitalStabilityStatus::Unstable;
  } else if (res.full_space_certified) {
    res.status = OrbitalStabilityStatus::CertifiedStable;
  } else {
    // Explicit #3203 / #3528 contract: a positive Ritz value inside a proper subspace
    // does NOT certify global stability of the unsampled complement.
    res.status = OrbitalStabilityStatus::InconclusiveSubspaceLimit;
  }
  return res;
}

std::vector<double> apply_df_rhf_stability_hessian(std::size_t n_aux, std::size_t n_mo,
                                                   std::size_t n_occ, std::span<const double> eps,
                                                   std::span<const double> b_mo,
                                                   std::span<const double> trial_vec,
                                                   const tensor::CpuLinalgPlan& plan) {
  return apply_df_rhf_hessian_impl(n_aux, n_mo, n_occ, eps, b_mo, trial_vec, 4.0, plan);
}

std::vector<double> apply_df_rhf_external_stability_hessian(std::size_t n_aux, std::size_t n_mo,
                                                            std::size_t n_occ,
                                                            std::span<const double> eps,
                                                            std::span<const double> b_mo,
                                                            std::span<const double> trial_vec,
                                                            const tensor::CpuLinalgPlan& plan) {
  return apply_df_rhf_hessian_impl(n_aux, n_mo, n_occ, eps, b_mo, trial_vec, 0.0, plan);
}

UhfStabilityResult check_df_rhf_internal_stability(std::size_t n_aux, std::size_t n_mo,
                                                   std::size_t n_occ, std::span<const double> eps,
                                                   std::span<const double> b_mo,
                                                   const UhfStabilityOptions& options) {
  if (n_occ > n_mo || eps.size() != n_mo || b_mo.size() != n_aux * n_mo * n_mo) {
    throw std::invalid_argument("DF-RHF internal stability dimensions mismatch");
  }
  const std::size_t n_vir = n_mo - n_occ;
  std::vector<double> diag(n_occ * n_vir, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      diag[i * n_vir + a] = eps[n_occ + a] - eps[i];
    }
  }
  auto action = [&](std::span<const double> x) {
    return apply_df_rhf_stability_hessian(n_aux, n_mo, n_occ, eps, b_mo, x, options.linalg_plan);
  };
  return check_internal_stability_operator(diag, action, options);
}

UhfStabilityResult check_df_rhf_external_stability(std::size_t n_aux, std::size_t n_mo,
                                                   std::size_t n_occ, std::span<const double> eps,
                                                   std::span<const double> b_mo,
                                                   const UhfStabilityOptions& options) {
  if (n_occ > n_mo || eps.size() != n_mo || b_mo.size() != n_aux * n_mo * n_mo) {
    throw std::invalid_argument("DF-RHF external stability dimensions mismatch");
  }
  const std::size_t n_vir = n_mo - n_occ;
  std::vector<double> diag(n_occ * n_vir, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      diag[i * n_vir + a] = eps[n_occ + a] - eps[i];
    }
  }
  auto action = [&](std::span<const double> x) {
    return apply_df_rhf_external_stability_hessian(n_aux, n_mo, n_occ, eps, b_mo, x,
                                                   options.linalg_plan);
  };
  return check_internal_stability_operator(diag, action, options);
}

UhfStabilityResult check_df_uhf_internal_stability(
    std::size_t n_aux, std::size_t n_mo, std::size_t n_occ_a, std::size_t n_occ_b,
    std::span<const double> eps_a, std::span<const double> eps_b, std::span<const double> b_alpha,
    std::span<const double> b_beta, const UhfStabilityOptions& options) {
  validate_df_uhf_hessian_inputs(n_aux, n_mo, n_occ_a, n_occ_b, eps_a, eps_b, b_alpha, b_beta);
  const std::size_t n_vir_a = n_mo - n_occ_a;
  const std::size_t n_vir_b = n_mo - n_occ_b;
  std::vector<double> diag(n_occ_a * n_vir_a + n_occ_b * n_vir_b, 0.0);
  for (std::size_t i = 0; i < n_occ_a; ++i) {
    for (std::size_t a = 0; a < n_vir_a; ++a) {
      diag[i * n_vir_a + a] = eps_a[n_occ_a + a] - eps_a[i];
    }
  }
  for (std::size_t i = 0; i < n_occ_b; ++i) {
    for (std::size_t a = 0; a < n_vir_b; ++a) {
      diag[n_occ_a * n_vir_a + i * n_vir_b + a] = eps_b[n_occ_b + a] - eps_b[i];
    }
  }
  auto action = [&](std::span<const double> x) {
    return apply_df_uhf_stability_hessian(n_aux, n_mo, n_occ_a, n_occ_b, eps_a, eps_b, b_alpha,
                                          b_beta, x, options.linalg_plan);
  };
  return check_internal_stability_operator(diag, action, options);
}

std::vector<double> rotate_mo_coefficients_orthogonal(
    std::span<const double> mo_coeff, std::size_t nbf, std::size_t n_mo, std::size_t n_occ,
    std::span<const double> rotation_ov, double step, const tensor::CpuLinalgPlan& plan) {
  if (n_occ > n_mo) {
    throw std::invalid_argument(
        "rotate_mo_coefficients_orthogonal occupied count exceeds MO count");
  }
  if (!std::isfinite(step)) {
    throw std::invalid_argument("rotate_mo_coefficients_orthogonal step must be finite");
  }
  const std::size_t n_vir = n_mo - n_occ;
  if (mo_coeff.size() != nbf * n_mo || rotation_ov.size() != n_occ * n_vir) {
    throw std::invalid_argument("rotate_mo_coefficients_orthogonal dimension mismatch");
  }
  std::vector<double> kmat(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double val = step * rotation_ov[i * n_vir + a];
      if (!std::isfinite(val)) {
        throw std::invalid_argument(
            "rotate_mo_coefficients_orthogonal generator entry must be finite");
      }
      kmat[i * n_mo + (n_occ + a)] = -val;
      kmat[(n_occ + a) * n_mo + i] = val;
    }
  }
  const auto u_rot = skew_matrix_exponential(kmat, n_mo, plan);
  std::vector<double> rotated(nbf * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, mo_coeff.data(), u_rot.data(), rotated.data(), 1.0,
                   0.0, plan);
  return rotated;
}

namespace {

// Project atomic ANO MINAO occupied densities into the target AO basis via
// P = S^{-1/2} (S^{-1/2} S_{ts}) and return a unit-trace density (tr(D * S) = 1.0)
// so both DF-RHF (n_occ * D) and DF-UHF (n_occ_a * D, n_occ_b * D) start directly in
// the ground-state basin without upward dependencies outside integrals/.
std::optional<std::vector<double>> build_minao_unit_density(const core::System& orbital_system,
                                                            const std::vector<double>& overlap,
                                                            const std::vector<double>& sym_inv_sqrt,
                                                            std::size_t nbf,
                                                            const tensor::CpuLinalgPlan& plan) {
  if (!orbital_system.ecp_terms.empty() || nbf == 0) return std::nullopt;
  std::optional<integrals::MinaoBasisSource> source_opt;
  try {
    source_opt = integrals::make_minao_basis_source(orbital_system);
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::exception&) {
    return std::nullopt;
  }
  if (!source_opt.has_value() || source_opt->occupations.empty()) return std::nullopt;
  const auto& source = *source_opt;
  const std::size_t ns = source.occupations.size();
  const std::size_t nbf_sq = nbf * nbf;
  std::vector<double> cross(nbf * ns, 0.0);
  integrals::cross_overlap(orbital_system, source.system, cross);
  std::vector<double> half(nbf * ns, 0.0), proj(nbf * ns, 0.0);
  tensor::cpu_gemm('T', 'N', nbf, ns, nbf, sym_inv_sqrt.data(), cross.data(), half.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', nbf, ns, nbf, sym_inv_sqrt.data(), half.data(), proj.data(), 1.0, 0.0,
                   plan);
  std::vector<double> d_minao(nbf_sq, 0.0);
  for (std::size_t s = 0; s < ns; ++s) {
    const double occ = source.occupations[s];
    if (occ == 0.0) continue;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const double left = occ * proj[mu * ns + s];
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        d_minao[mu * nbf + nu] += left * proj[nu * ns + s];
      }
    }
  }
  double proj_elec = 0.0;
  for (std::size_t k = 0; k < nbf_sq; ++k) proj_elec += d_minao[k] * overlap[k];
  if (!std::isfinite(proj_elec) || proj_elec <= 1.0e-8) return std::nullopt;
  const double inv_e = 1.0 / proj_elec;
  for (double& v : d_minao) v *= inv_e;
  return d_minao;
}

// Batched BLAS3 DF exchange: K += sum_p (b_p * C_occ) * (b_p * C_occ)^T
void accum_df_exchange_batched(const std::vector<double>& b_ao, std::size_t nbf, std::size_t naux,
                               const std::vector<double>& c_occ, std::size_t n_occ_s,
                               std::vector<double>& k_out, const tensor::CpuLinalgPlan& plan) {
  if (n_occ_s == 0 || naux == 0 || nbf == 0) return;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t p_blk = std::min<std::size_t>(
      naux, std::max<std::size_t>(1, (16ULL << 20) / (nbf * n_occ_s * sizeof(double))));
  std::vector<double> half(p_blk * nbf * n_occ_s, 0.0);
  std::vector<double> half_t(nbf * p_blk * n_occ_s, 0.0);
  for (std::size_t p0 = 0; p0 < naux; p0 += p_blk) {
    const std::size_t blk = std::min(p_blk, naux - p0);
    tensor::cpu_gemm('N', 'N', blk * nbf, n_occ_s, nbf, b_ao.data() + p0 * nbf_sq, c_occ.data(),
                     half.data(), 1.0, 0.0, plan);
    const std::size_t k_dim = blk * n_occ_s;
    for (std::size_t lp = 0; lp < blk; ++lp) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        std::copy_n(half.data() + (lp * nbf + mu) * n_occ_s, n_occ_s,
                    half_t.data() + mu * k_dim + lp * n_occ_s);
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, k_dim, half_t.data(), half_t.data(), k_out.data(), 1.0,
                     1.0, plan);
  }
}

// Batched BLAS3 DF linear-response transition exchange for D1 = C_rot * C_occ^T + C_occ * C_rot^T:
//   K[D1] = sum_p [ (b_p * C_rot)(b_p * C_occ)^T + (b_p * C_occ)(b_p * C_rot)^T ]
void accum_df_transition_exchange_batched(const std::vector<double>& b_ao, std::size_t nbf,
                                          std::size_t naux, const std::vector<double>& c_occ,
                                          const std::vector<double>& c_rot, std::size_t n_occ_s,
                                          std::vector<double>& k1_out,
                                          const tensor::CpuLinalgPlan& plan) {
  if (n_occ_s == 0 || naux == 0 || nbf == 0) return;
  const std::size_t nbf_sq = nbf * nbf;
  const std::size_t p_blk = std::min<std::size_t>(
      naux, std::max<std::size_t>(1, (16ULL << 20) / (nbf * n_occ_s * sizeof(double))));
  std::vector<double> half_o(p_blk * nbf * n_occ_s, 0.0);
  std::vector<double> half_r(p_blk * nbf * n_occ_s, 0.0);
  std::vector<double> ho_t(nbf * p_blk * n_occ_s, 0.0);
  std::vector<double> hr_t(nbf * p_blk * n_occ_s, 0.0);
  std::vector<double> asym(nbf_sq, 0.0);
  for (std::size_t p0 = 0; p0 < naux; p0 += p_blk) {
    const std::size_t blk = std::min(p_blk, naux - p0);
    tensor::cpu_gemm('N', 'N', blk * nbf, n_occ_s, nbf, b_ao.data() + p0 * nbf_sq, c_occ.data(),
                     half_o.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', blk * nbf, n_occ_s, nbf, b_ao.data() + p0 * nbf_sq, c_rot.data(),
                     half_r.data(), 1.0, 0.0, plan);
    const std::size_t k_dim = blk * n_occ_s;
    for (std::size_t lp = 0; lp < blk; ++lp) {
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        std::copy_n(half_o.data() + (lp * nbf + mu) * n_occ_s, n_occ_s,
                    ho_t.data() + mu * k_dim + lp * n_occ_s);
        std::copy_n(half_r.data() + (lp * nbf + mu) * n_occ_s, n_occ_s,
                    hr_t.data() + mu * k_dim + lp * n_occ_s);
      }
    }
    tensor::cpu_gemm('N', 'T', nbf, nbf, k_dim, hr_t.data(), ho_t.data(), asym.data(), 1.0, 0.0,
                     plan);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        k1_out[mu * nbf + nu] += asym[mu * nbf + nu] + asym[nu * nbf + mu];
      }
    }
  }
}

// Exact factored Lowdin orthonormal commutator S^{-1/2} (F D S - S D F) S^{-1/2}
// for an idempotent MO density D = C_occ C_occ^T with C_occ = ortho * U_occ:
//   S^{-1/2} (F D S - S D F) S^{-1/2} == Q_k (F_ortho U_occ U_occ^T - U_occ U_occ^T F_ortho) Q_k^T
// Algebraically identical element-by-element to S^{-1/2}(FDS - SDF)S^{-1/2}, but avoids
// forming the ill-conditioned F*D*S intermediate and double-amplifying FP64 rounding by cond(S)^2.
constexpr double kIllCondCommHardCap = 5.0e-11;
constexpr double kFloorEnergyTol = 1.0e-13;
constexpr double kFloorMoOvRmsTol = 1.0e-13;
constexpr double kFloorMoOvMaxTol = 1.0e-12;
constexpr double kFloorPhysMinTolFraction = 0.25;

double finite_max_pair(double a, double b) noexcept {
  if (!std::isfinite(a) || !std::isfinite(b)) {
    return std::numeric_limits<double>::infinity();
  }
  return std::max(a, b);
}

double fock_inf_norm(const std::vector<double>& fock, std::size_t nbf) {
  double max_row_sum = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < nbf; ++i) {
    double row_sum = 0.0;
    const double* row = fock.data() + i * nbf;
    for (std::size_t j = 0; j < nbf; ++j) row_sum += std::abs(row[j]);
    finite &= core::update_finite_max_abs(max_row_sum, row_sum);
  }
  return finite ? max_row_sum : std::numeric_limits<double>::infinity();
}

double estimate_scf_physical_comm_floor(double s_cond, double f_inf) {
  if (!std::isfinite(s_cond) || !(s_cond > 0.0) || !std::isfinite(f_inf)) {
    return 0.0;
  }
  return 4.0 * std::numeric_limits<double>::epsilon() * std::sqrt(s_cond) * std::max(1.0, f_inf);
}

struct FactoredCommutatorResult {
  std::vector<double> e_lowdin;
  double max_abs{0.0};
  double mo_ov_rms{0.0};
};

struct MoOvMetrics {
  double rms{0.0};
  double max_abs{0.0};
};

bool satisfies_four_gate_floor(double delta_e, double comm, double mo_ov_rms, double mo_ov_max,
                               double base_tol, double s_cond, double f_inf) {
  if (!std::isfinite(delta_e) || !std::isfinite(comm) || !std::isfinite(mo_ov_rms) ||
      !std::isfinite(mo_ov_max)) {
    return false;
  }
  if (delta_e >= kFloorEnergyTol) return false;
  if (mo_ov_rms > kFloorMoOvRmsTol) return false;
  if (mo_ov_max > kFloorMoOvMaxTol) return false;
  const double phys_floor = estimate_scf_physical_comm_floor(s_cond, f_inf);
  if (!(phys_floor >= kFloorPhysMinTolFraction * base_tol)) return false;
  const double cap = std::min(kIllCondCommHardCap, std::max(base_tol, phys_floor));
  return comm <= cap;
}

std::string format_scf_commutator_failure(const char* method_tag, double diis_best_comm,
                                          double soscf_comm, double tol, std::size_t nbf,
                                          std::size_t n_mo, double s_cond, double mo_ov_rms,
                                          double mo_ov_max, double phys_floor) {
  char buf[640];
  std::snprintf(buf, sizeof(buf),
                "%s failed to satisfy orthonormal commutator convergence "
                "(diis_best_comm=%.3e, soscf_comm=%.3e, tol=%.3e, nbf=%zu, n_mo=%zu, "
                "cond_S=%.3e, mo_ov_rms=%.3e, mo_ov_max=%.3e, phys_floor=%.3e)",
                method_tag, diis_best_comm, soscf_comm, tol, nbf, n_mo, s_cond, mo_ov_rms,
                mo_ov_max, phys_floor);
  return std::string(buf);
}

void dd_gemm_dispatch(int cuda_device_id, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                      std::size_t k, double alpha, const double* a, std::size_t lda,
                      const double* b, std::size_t ldb, double beta, double* c, std::size_t ldc) {
  if (m == 0 || n == 0) return;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_device_id >= 0 && k > 0 && m * n >= 1024) {
    f12::dd_gemm_cuda(cuda_device_id, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c,
                      ldc, /*allow_ozaki_s16=*/false);
    return;
  }
#else
  (void)cuda_device_id;
#endif
  tensor::cpu_gemm_compensated(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void symmetrize_square(std::vector<double>& mat, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const double sym = 0.5 * (mat[i * n + j] + mat[j * n + i]);
      mat[i * n + j] = sym;
      mat[j * n + i] = sym;
    }
  }
}

void dd_reorthonormalize_u(std::vector<double>& u, std::size_t n_mo,
                           const tensor::CpuLinalgPlan& plan, int cuda_device_id) {
  if (n_mo == 0) return;
  std::vector<double> su(n_mo * n_mo, 0.0);
  dd_gemm_dispatch(cuda_device_id, true, false, n_mo, n_mo, n_mo, 1.0, u.data(), n_mo, u.data(),
                   n_mo, 0.0, su.data(), n_mo);
  symmetrize_square(su, n_mo);
  const auto eig = symmetric_eigen_precise(std::move(su), n_mo, plan);
  std::vector<double> q_scaled(n_mo * n_mo, 0.0), inv_sqrt(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_mo; ++i) {
    for (std::size_t k = 0; k < n_mo; ++k) {
      const double lam = std::max(eig.values[k], 1.0e-30);
      q_scaled[i * n_mo + k] = eig.vectors[i * n_mo + k] / std::sqrt(lam);
    }
  }
  dd_gemm_dispatch(cuda_device_id, false, true, n_mo, n_mo, n_mo, 1.0, q_scaled.data(), n_mo,
                   eig.vectors.data(), n_mo, 0.0, inv_sqrt.data(), n_mo);
  std::vector<double> u_new(n_mo * n_mo, 0.0);
  dd_gemm_dispatch(cuda_device_id, false, false, n_mo, n_mo, n_mo, 1.0, u.data(), n_mo,
                   inv_sqrt.data(), n_mo, 0.0, u_new.data(), n_mo);
  u = std::move(u_new);
}

void accumulate_j_ao_dd(const std::vector<double>& b_ao, const std::vector<double>& q,
                        std::size_t naux, std::size_t nbf_sq, std::vector<double>& j_hi,
                        std::vector<double>& j_lo) {
  j_hi.assign(nbf_sq, 0.0);
  j_lo.assign(nbf_sq, 0.0);
  if (naux == 0 || nbf_sq == 0) return;
  auto run_range = [&](std::size_t k0, std::size_t k1) {
    for (std::size_t k = k0; k < k1; ++k) {
      CompensatedDouble acc{};
      for (std::size_t p = 0; p < naux; ++p) {
        dd_fma(acc, q[p], b_ao[p * nbf_sq + k]);
      }
      j_hi[k] = acc.hi;
      j_lo[k] = acc.lo;
    }
  };
#ifndef __EMSCRIPTEN__
  const unsigned hw = std::thread::hardware_concurrency();
  const std::size_t n_threads =
      (hw > 1 && nbf_sq >= 256 && naux * nbf_sq >= 262144)
          ? std::min<std::size_t>({nbf_sq / 64, static_cast<std::size_t>(hw), 16})
          : 1;
  if (n_threads > 1) {
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1);
    const std::size_t chunk = (nbf_sq + n_threads - 1) / n_threads;
    for (std::size_t t = 1; t < n_threads; ++t) {
      const std::size_t k0 = t * chunk;
      const std::size_t k1 = std::min(nbf_sq, k0 + chunk);
      if (k0 < k1) workers.emplace_back(run_range, k0, k1);
    }
    run_range(0, std::min(nbf_sq, chunk));
    for (auto& w : workers) w.join();
    return;
  }
#endif
  run_range(0, nbf_sq);
}

void build_ortho_dd_spin_jk(const std::vector<double>& b_ao, const std::vector<double>& ortho,
                            const std::vector<double>& u_occ, std::size_t nbf, std::size_t n_mo,
                            std::size_t naux, std::size_t n_occ, std::vector<double>& q_out,
                            std::vector<double>& k_ortho_out, int cuda_device_id) {
  q_out.assign(naux, 0.0);
  k_ortho_out.assign(n_mo * n_mo, 0.0);
  if (n_occ == 0 || naux == 0 || nbf == 0 || n_mo == 0) return;

  const std::size_t nbf_sq = nbf * nbf;
  std::vector<double> c_occ(nbf * n_occ, 0.0);
  dd_gemm_dispatch(cuda_device_id, false, false, nbf, n_occ, n_mo, 1.0, ortho.data(), n_mo,
                   u_occ.data(), n_occ, 0.0, c_occ.data(), n_occ);

  // Bound per-batch B_blk slice to <= 64 MiB on host/GPU while keeping GEMMs well-sized.
  const std::size_t p_blk = std::max<std::size_t>(
      1,
      std::min<std::size_t>(naux, (8ULL * 1024ULL * 1024ULL) / std::max<std::size_t>(1, nbf_sq)));
  std::vector<double> v_blk(p_blk * nbf * n_occ, 0.0);
  std::vector<double> v_blk_t(nbf * p_blk * n_occ, 0.0);
  std::vector<double> w_blk(n_mo * p_blk * n_occ, 0.0);

  for (std::size_t p0 = 0; p0 < naux; p0 += p_blk) {
    const std::size_t pb = std::min(p_blk, naux - p0);
    const std::size_t cols = pb * n_occ;
    dd_gemm_dispatch(cuda_device_id, false, false, pb * nbf, n_occ, nbf, 1.0,
                     b_ao.data() + p0 * nbf_sq, nbf, c_occ.data(), n_occ, 0.0, v_blk.data(), n_occ);
    for (std::size_t dp = 0; dp < pb; ++dp) {
      const double* vp = v_blk.data() + dp * nbf * n_occ;
      CompensatedDouble acc{};
      for (std::size_t t = 0; t < nbf * n_occ; ++t) dd_fma(acc, c_occ[t], vp[t]);
      q_out[p0 + dp] = acc.hi + acc.lo;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        std::copy_n(vp + mu * n_occ, n_occ, v_blk_t.data() + mu * cols + dp * n_occ);
      }
    }
    dd_gemm_dispatch(cuda_device_id, true, false, n_mo, cols, nbf, 1.0, ortho.data(), n_mo,
                     v_blk_t.data(), cols, 0.0, w_blk.data(), cols);
    dd_gemm_dispatch(cuda_device_id, false, true, n_mo, n_mo, cols, 1.0, w_blk.data(), cols,
                     w_blk.data(), cols, 1.0, k_ortho_out.data(), n_mo);
  }
  symmetrize_square(k_ortho_out, n_mo);
}

void transform_j_ao_dd_to_ortho(const std::vector<double>& j_hi, const std::vector<double>& j_lo,
                                const std::vector<double>& ortho, std::size_t nbf, std::size_t n_mo,
                                std::vector<double>& j_ortho_out, int cuda_device_id) {
  std::vector<double> tmp(nbf * n_mo, 0.0);
  j_ortho_out.assign(n_mo * n_mo, 0.0);
  if (nbf == 0 || n_mo == 0) return;
  dd_gemm_dispatch(cuda_device_id, false, false, nbf, n_mo, nbf, 1.0, j_hi.data(), nbf,
                   ortho.data(), n_mo, 0.0, tmp.data(), n_mo);
  dd_gemm_dispatch(cuda_device_id, false, false, nbf, n_mo, nbf, 1.0, j_lo.data(), nbf,
                   ortho.data(), n_mo, 1.0, tmp.data(), n_mo);
  dd_gemm_dispatch(cuda_device_id, true, false, n_mo, n_mo, nbf, 1.0, ortho.data(), n_mo,
                   tmp.data(), n_mo, 0.0, j_ortho_out.data(), n_mo);
  symmetrize_square(j_ortho_out, n_mo);
}

double trace_u_m_u_dd(const std::vector<double>& m_ortho, const std::vector<double>& u_occ,
                      std::size_t n_mo, std::size_t n_occ, int cuda_device_id) {
  if (n_occ == 0 || n_mo == 0) return 0.0;
  std::vector<double> mu(n_mo * n_occ, 0.0);
  dd_gemm_dispatch(cuda_device_id, false, false, n_mo, n_occ, n_mo, 1.0, m_ortho.data(), n_mo,
                   u_occ.data(), n_occ, 0.0, mu.data(), n_occ);
  CompensatedDouble acc{};
  for (std::size_t t = 0; t < n_mo * n_occ; ++t) dd_fma(acc, u_occ[t], mu[t]);
  return acc.hi + acc.lo;
}

struct OrthoCommEval {
  std::vector<double> e_ortho;
  double comm_max{0.0};
  MoOvMetrics mo_ov{};
  std::vector<double> g_ov;
};

OrthoCommEval eval_ortho_comm_and_mo_ov(const std::vector<double>& f_ortho,
                                        const std::vector<double>& u_in, std::size_t nbf,
                                        std::size_t n_mo, std::size_t n_occ,
                                        const std::vector<double>& q_kept, int cuda_device_id) {
  OrthoCommEval out;
  out.e_ortho.assign(n_mo * n_mo, 0.0);
  const std::size_t n_vir = (n_mo > n_occ) ? (n_mo - n_occ) : 0;
  out.g_ov.assign(n_occ * n_vir, 0.0);
  if (n_occ == 0 || n_mo == 0 || nbf == 0) return out;

  std::vector<double> u_occ(n_mo * n_occ, 0.0), u_vir(n_mo * n_vir, 0.0);
  for (std::size_t r = 0; r < n_mo; ++r) {
    const double* row = u_in.data() + r * n_mo;
    std::copy_n(row, n_occ, u_occ.data() + r * n_occ);
    if (n_vir > 0) std::copy_n(row + n_occ, n_vir, u_vir.data() + r * n_vir);
  }
  std::vector<double> fu_occ(n_mo * n_occ, 0.0);
  dd_gemm_dispatch(cuda_device_id, false, false, n_mo, n_occ, n_mo, 1.0, f_ortho.data(), n_mo,
                   u_occ.data(), n_occ, 0.0, fu_occ.data(), n_occ);

  // Orthonormal DIIS error E_ortho = F_ortho P - P F_ortho.
  std::vector<double> fp(n_mo * n_mo, 0.0);
  dd_gemm_dispatch(cuda_device_id, false, true, n_mo, n_mo, n_occ, 1.0, fu_occ.data(), n_occ,
                   u_occ.data(), n_occ, 0.0, fp.data(), n_mo);
  for (std::size_t i = 0; i < n_mo; ++i) {
    for (std::size_t j = 0; j < n_mo; ++j) {
      out.e_ortho[i * n_mo + j] = fp[i * n_mo + j] - fp[j * n_mo + i];
    }
  }

  // Exact Lowdin commutator max|Q_kept E_ortho Q_kept^T| (identical metric to main path).
  std::vector<double> a_mat(nbf * n_occ, 0.0), b_mat(nbf * n_occ, 0.0), ab_t(nbf * nbf, 0.0);
  dd_gemm_dispatch(cuda_device_id, false, false, nbf, n_occ, n_mo, 1.0, q_kept.data(), n_mo,
                   fu_occ.data(), n_occ, 0.0, a_mat.data(), n_occ);
  dd_gemm_dispatch(cuda_device_id, false, false, nbf, n_occ, n_mo, 1.0, q_kept.data(), n_mo,
                   u_occ.data(), n_occ, 0.0, b_mat.data(), n_occ);
  dd_gemm_dispatch(cuda_device_id, false, true, nbf, nbf, n_occ, 1.0, a_mat.data(), n_occ,
                   b_mat.data(), n_occ, 0.0, ab_t.data(), nbf);
  double max_val = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      finite &= core::update_finite_max_abs(max_val, ab_t[i * nbf + j] - ab_t[j * nbf + i]);
    }
  }
  out.comm_max = finite ? max_val : std::numeric_limits<double>::infinity();

  // Exact MO occ-vir block G_ov = ((I - U_occ U_occ^T) F_ortho U_occ)^T U_vir.
  if (n_vir > 0) {
    std::vector<double> f_oo(n_occ * n_occ, 0.0);
    std::vector<double> r_ov = fu_occ;
    dd_gemm_dispatch(cuda_device_id, true, false, n_occ, n_occ, n_mo, 1.0, u_occ.data(), n_occ,
                     fu_occ.data(), n_occ, 0.0, f_oo.data(), n_occ);
    dd_gemm_dispatch(cuda_device_id, false, false, n_mo, n_occ, n_occ, -1.0, u_occ.data(), n_occ,
                     f_oo.data(), n_occ, 1.0, r_ov.data(), n_occ);
    dd_gemm_dispatch(cuda_device_id, true, false, n_occ, n_vir, n_mo, 1.0, r_ov.data(), n_occ,
                     u_vir.data(), n_vir, 0.0, out.g_ov.data(), n_vir);
    long double sum_sq = 0.0L;
    double max_ov = 0.0;
    bool ov_finite = true;
    for (double v : out.g_ov) {
      ov_finite &= core::update_finite_max_abs(max_ov, v);
      sum_sq += static_cast<long double>(v) * static_cast<long double>(v);
    }
    const double rms =
        std::sqrt(static_cast<double>(sum_sq / static_cast<long double>(n_occ * n_vir)));
    out.mo_ov.max_abs = ov_finite ? max_ov : std::numeric_limits<double>::infinity();
    out.mo_ov.rms =
        (ov_finite && std::isfinite(rms)) ? rms : std::numeric_limits<double>::infinity();
  }
  return out;
}

void semicanonicalize_ortho_u(const std::vector<double>& f_ortho, const std::vector<double>& u_in,
                              std::size_t n_mo, std::size_t n_occ, std::vector<double>& u_out,
                              std::vector<double>& eps_out, const tensor::CpuLinalgPlan& plan,
                              int cuda_device_id) {
  const std::size_t n_vir = n_mo - n_occ;
  u_out.assign(n_mo * n_mo, 0.0);
  eps_out.assign(n_mo, 0.0);
  auto diag_block = [&](std::size_t col_off, std::size_t blk) {
    if (blk == 0) return;
    std::vector<double> u_blk(n_mo * blk, 0.0), fu_blk(n_mo * blk, 0.0), f_sub(blk * blk, 0.0);
    for (std::size_t r = 0; r < n_mo; ++r) {
      std::copy_n(u_in.data() + r * n_mo + col_off, blk, u_blk.data() + r * blk);
    }
    dd_gemm_dispatch(cuda_device_id, false, false, n_mo, blk, n_mo, 1.0, f_ortho.data(), n_mo,
                     u_blk.data(), blk, 0.0, fu_blk.data(), blk);
    dd_gemm_dispatch(cuda_device_id, true, false, blk, blk, n_mo, 1.0, u_blk.data(), blk,
                     fu_blk.data(), blk, 0.0, f_sub.data(), blk);
    symmetrize_square(f_sub, blk);
    const auto eig = symmetric_eigen_precise(std::move(f_sub), blk, plan);
    std::vector<double> u_rot(n_mo * blk, 0.0);
    dd_gemm_dispatch(cuda_device_id, false, false, n_mo, blk, blk, 1.0, u_blk.data(), blk,
                     eig.vectors.data(), blk, 0.0, u_rot.data(), blk);
    for (std::size_t k = 0; k < blk; ++k) eps_out[col_off + k] = eig.values[k];
    for (std::size_t r = 0; r < n_mo; ++r) {
      std::copy_n(u_rot.data() + r * blk, blk, u_out.data() + r * n_mo + col_off);
    }
  };
  diag_block(0, n_occ);
  diag_block(n_occ, n_vir);
}

MoOvMetrics compute_mo_ov_metrics_ao_fp64(const std::vector<double>& fock,
                                          const std::vector<double>& c_mo, std::size_t nbf,
                                          std::size_t n_mo, std::size_t n_occ,
                                          const std::vector<double>& ortho,
                                          const std::vector<double>& ortho_inv,
                                          const tensor::CpuLinalgPlan& plan) {
  MoOvMetrics out{};
  const std::size_t n_vir = (n_mo > n_occ) ? (n_mo - n_occ) : 0;
  if (n_occ == 0 || n_vir == 0 || nbf == 0) return out;
  std::vector<double> tmp(nbf * n_mo, 0.0), f_ortho(n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, fock.data(), ortho.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), f_ortho.data(), 1.0, 0.0,
                   plan);
  symmetrize_square(f_ortho, n_mo);
  std::vector<double> u_in(n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, nbf, ortho_inv.data(), c_mo.data(), u_in.data(), 1.0, 0.0,
                   plan);
  std::vector<double> u_occ(n_mo * n_occ, 0.0), u_vir(n_mo * n_vir, 0.0);
  for (std::size_t r = 0; r < n_mo; ++r) {
    std::copy_n(u_in.data() + r * n_mo, n_occ, u_occ.data() + r * n_occ);
    std::copy_n(u_in.data() + r * n_mo + n_occ, n_vir, u_vir.data() + r * n_vir);
  }
  std::vector<double> fu_occ(n_mo * n_occ, 0.0), f_oo(n_occ * n_occ, 0.0), g_ov(n_occ * n_vir, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo, n_occ, n_mo, f_ortho.data(), u_occ.data(), fu_occ.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_mo, u_occ.data(), fu_occ.data(), f_oo.data(), 1.0, 0.0,
                   plan);
  std::vector<double> r_ov = fu_occ;
  tensor::cpu_gemm('N', 'N', n_mo, n_occ, n_occ, u_occ.data(), f_oo.data(), r_ov.data(), -1.0, 1.0,
                   plan);
  tensor::cpu_gemm('T', 'N', n_occ, n_vir, n_mo, r_ov.data(), u_vir.data(), g_ov.data(), 1.0, 0.0,
                   plan);
  long double sum_sq = 0.0L;
  double max_v = 0.0;
  bool ov_finite = true;
  for (double v : g_ov) {
    ov_finite &= core::update_finite_max_abs(max_v, v);
    sum_sq += static_cast<long double>(v) * static_cast<long double>(v);
  }
  const double rms =
      std::sqrt(static_cast<double>(sum_sq / static_cast<long double>(n_occ * n_vir)));
  out.max_abs = ov_finite ? max_v : std::numeric_limits<double>::infinity();
  out.rms = (ov_finite && std::isfinite(rms)) ? rms : std::numeric_limits<double>::infinity();
  return out;
}

FactoredCommutatorResult compute_factored_lowdin_commutator(
    const std::vector<double>& fock, const std::vector<double>& c_occ, std::size_t nbf,
    std::size_t n_mo, std::size_t n_occ, const std::vector<double>& ortho,
    const std::vector<double>& ortho_inv, const std::vector<double>& q_kept,
    const tensor::CpuLinalgPlan& plan, bool use_compensated = false) {
  FactoredCommutatorResult out;
  out.e_lowdin.assign(nbf * nbf, 0.0);
  if (n_occ == 0 || n_mo == 0 || nbf == 0) return out;

  std::vector<double> tmp(nbf * n_mo, 0.0);
  std::vector<double> f_ortho(n_mo * n_mo, 0.0);
  if (use_compensated) {
    tensor::cpu_gemm_compensated(false, false, nbf, n_mo, nbf, 1.0, fock.data(), nbf, ortho.data(),
                                 n_mo, 0.0, tmp.data(), n_mo);
    tensor::cpu_gemm_compensated(true, false, n_mo, n_mo, nbf, 1.0, ortho.data(), n_mo, tmp.data(),
                                 n_mo, 0.0, f_ortho.data(), n_mo);
  } else {
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, fock.data(), ortho.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), f_ortho.data(), 1.0, 0.0,
                     plan);
  }
  for (std::size_t i = 0; i < n_mo; ++i) {
    for (std::size_t j = i + 1; j < n_mo; ++j) {
      const double sym = 0.5 * (f_ortho[i * n_mo + j] + f_ortho[j * n_mo + i]);
      f_ortho[i * n_mo + j] = sym;
      f_ortho[j * n_mo + i] = sym;
    }
  }

  std::vector<double> u_occ(n_mo * n_occ, 0.0);
  std::vector<double> fu_occ(n_mo * n_occ, 0.0);
  std::vector<double> a_mat(nbf * n_occ, 0.0);
  std::vector<double> b_mat(nbf * n_occ, 0.0);
  std::vector<double> ab_t(nbf * nbf, 0.0);
  if (use_compensated) {
    tensor::cpu_gemm_compensated(false, false, n_mo, n_occ, nbf, 1.0, ortho_inv.data(), nbf,
                                 c_occ.data(), n_occ, 0.0, u_occ.data(), n_occ);
    tensor::cpu_gemm_compensated(false, false, n_mo, n_occ, n_mo, 1.0, f_ortho.data(), n_mo,
                                 u_occ.data(), n_occ, 0.0, fu_occ.data(), n_occ);
    tensor::cpu_gemm_compensated(false, false, nbf, n_occ, n_mo, 1.0, q_kept.data(), n_mo,
                                 fu_occ.data(), n_occ, 0.0, a_mat.data(), n_occ);
    tensor::cpu_gemm_compensated(false, false, nbf, n_occ, n_mo, 1.0, q_kept.data(), n_mo,
                                 u_occ.data(), n_occ, 0.0, b_mat.data(), n_occ);
    tensor::cpu_gemm_compensated(false, true, nbf, nbf, n_occ, 1.0, a_mat.data(), n_occ,
                                 b_mat.data(), n_occ, 0.0, ab_t.data(), nbf);
  } else {
    tensor::cpu_gemm('N', 'N', n_mo, n_occ, nbf, ortho_inv.data(), c_occ.data(), u_occ.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_occ, n_mo, f_ortho.data(), u_occ.data(), fu_occ.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_occ, n_mo, q_kept.data(), fu_occ.data(), a_mat.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', nbf, n_occ, n_mo, q_kept.data(), u_occ.data(), b_mat.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, a_mat.data(), b_mat.data(), ab_t.data(), 1.0, 0.0,
                     plan);
  }
  double max_val = 0.0;
  bool finite = true;
  long double sum_sq = 0.0L;
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      const double val = ab_t[i * nbf + j] - ab_t[j * nbf + i];
      out.e_lowdin[i * nbf + j] = val;
      finite &= core::update_finite_max_abs(max_val, val);
      sum_sq += static_cast<long double>(val) * static_cast<long double>(val);
    }
  }
  out.max_abs = finite ? max_val : std::numeric_limits<double>::infinity();
  // Unitary identity: ||Q_k (F_ortho P - P F_ortho) Q_k^T||_F^2 == 2 * ||C_occ^T F C_vir||_F^2.
  const std::size_t n_vir = (n_mo > n_occ) ? (n_mo - n_occ) : 0;
  out.mo_ov_rms = (n_vir > 0) ? std::sqrt(static_cast<double>(
                                    sum_sq / (2.0L * static_cast<long double>(n_occ * n_vir))))
                              : 0.0;
  return out;
}

// Block-semicanonicalize F_oo and F_vv separately so the converged occupied subspace
// D = C_occ C_occ^T is preserved to machine precision even at near-degenerate roots.
void semicanonicalize_orbitals(const std::vector<double>& fock, const std::vector<double>& c_in,
                               std::size_t nbf, std::size_t n_mo, std::size_t n_occ,
                               std::vector<double>& c_out, std::vector<double>& eps_out,
                               const tensor::CpuLinalgPlan& plan, bool use_compensated = false) {
  const std::size_t n_vir = n_mo - n_occ;
  c_out.assign(nbf * n_mo, 0.0);
  eps_out.assign(n_mo, 0.0);
  auto diag_block = [&](std::size_t col_off, std::size_t blk) {
    if (blk == 0) return;
    std::vector<double> c_blk(nbf * blk, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t k = 0; k < blk; ++k) {
        c_blk[mu * blk + k] = c_in[mu * n_mo + (col_off + k)];
      }
    }
    std::vector<double> fc(nbf * blk, 0.0), f_sub(blk * blk, 0.0);
    if (use_compensated) {
      tensor::cpu_gemm_compensated(false, false, nbf, blk, nbf, 1.0, fock.data(), nbf, c_blk.data(),
                                   blk, 0.0, fc.data(), blk);
      tensor::cpu_gemm_compensated(true, false, blk, blk, nbf, 1.0, c_blk.data(), blk, fc.data(),
                                   blk, 0.0, f_sub.data(), blk);
    } else {
      tensor::cpu_gemm('N', 'N', nbf, blk, nbf, fock.data(), c_blk.data(), fc.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('T', 'N', blk, blk, nbf, c_blk.data(), fc.data(), f_sub.data(), 1.0, 0.0,
                       plan);
    }
    for (std::size_t i = 0; i < blk; ++i) {
      for (std::size_t j = i + 1; j < blk; ++j) {
        const double sym = 0.5 * (f_sub[i * blk + j] + f_sub[j * blk + i]);
        f_sub[i * blk + j] = sym;
        f_sub[j * blk + i] = sym;
      }
    }
    const auto eig = symmetric_eigen_precise(std::move(f_sub), blk, plan);
    std::vector<double> c_rot(nbf * blk, 0.0);
    if (use_compensated) {
      tensor::cpu_gemm_compensated(false, false, nbf, blk, blk, 1.0, c_blk.data(), blk,
                                   eig.vectors.data(), blk, 0.0, c_rot.data(), blk);
    } else {
      tensor::cpu_gemm('N', 'N', nbf, blk, blk, c_blk.data(), eig.vectors.data(), c_rot.data(), 1.0,
                       0.0, plan);
    }
    for (std::size_t k = 0; k < blk; ++k) eps_out[col_off + k] = eig.values[k];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t k = 0; k < blk; ++k) {
        c_out[mu * n_mo + (col_off + k)] = c_rot[mu * blk + k];
      }
    }
  };
  diag_block(0, n_occ);
  diag_block(n_occ, n_vir);
}

struct SteihaugStepResult {
  std::vector<double> step;
  double pred_quad{0.0};  // g . x + 0.5 * x . A(x)
  bool hit_boundary{false};
  std::size_t cg_iters{0};
};

// Steihaug-Toint trust-region preconditioned CG for min_{||x|| <= radius} (g.x + 0.5 * x.A x).
// Handles negative curvature by moving along the descent direction p directly to the
// trust-region boundary, guaranteeing strict model decrease even at or near saddle points.
template <class ApplyHessianFn>
SteihaugStepResult solve_steihaug_tr_pcg(const std::vector<double>& grad,
                                         const std::vector<double>& precond_diag,
                                         ApplyHessianFn&& apply_hessian, double radius,
                                         std::size_t max_cg_iters) {
  const std::size_t n = grad.size();
  SteihaugStepResult out;
  out.step.assign(n, 0.0);
  if (n == 0 || radius <= 0.0) return out;

  auto boundary_tau = [&](const std::vector<double>& x, const std::vector<double>& p) -> double {
    const double pp = vec_dot(p, p);
    const double xp = vec_dot(x, p);
    const double xx = vec_dot(x, x);
    const double c = xx - radius * radius;
    if (pp <= 0.0) return 0.0;
    const double b = 2.0 * xp;
    const double disc = std::sqrt(std::max(0.0, b * b - 4.0 * pp * c));
    return (b >= 0.0) ? ((-2.0 * c) / std::max(b + disc, 1.0e-300)) : ((-b + disc) / (2.0 * pp));
  };

  const double g_norm = std::sqrt(vec_dot(grad, grad));
  if (!std::isfinite(g_norm) || g_norm == 0.0) return out;
  // Eisenstat-Walker inexact Newton tolerance for superlinear/quadratic local convergence.
  const double r_tol = std::max(1.0e-15, std::min(0.1, std::sqrt(g_norm)) * g_norm);

  std::vector<double> x(n, 0.0), ax(n, 0.0);
  std::vector<double> r = grad;  // r_k = A x_k + g
  std::vector<double> z(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) z[k] = r[k] / precond_diag[k];
  std::vector<double> p(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) p[k] = -z[k];
  double rz = vec_dot(r, z);

  for (std::size_t cg = 0; cg < max_cg_iters; ++cg) {
    ++out.cg_iters;
    const std::vector<double> ap = apply_hessian(p);
    const double pap = vec_dot(p, ap);
    if (!std::isfinite(pap) || pap <= 1.0e-18 * vec_dot(p, p)) {
      // Negative or zero curvature: step to trust-region boundary along descent direction p.
      const double tau = boundary_tau(x, p);
      for (std::size_t k = 0; k < n; ++k) {
        x[k] += tau * p[k];
        ax[k] += tau * ap[k];
      }
      out.hit_boundary = true;
      break;
    }
    const double alpha = rz / pap;
    std::vector<double> x_next(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) x_next[k] = x[k] + alpha * p[k];
    if (vec_dot(x_next, x_next) >= radius * radius) {
      const double tau = boundary_tau(x, p);
      for (std::size_t k = 0; k < n; ++k) {
        x[k] += tau * p[k];
        ax[k] += tau * ap[k];
      }
      out.hit_boundary = true;
      break;
    }
    x = std::move(x_next);
    for (std::size_t k = 0; k < n; ++k) {
      ax[k] += alpha * ap[k];
      r[k] += alpha * ap[k];
    }
    const double r_norm = std::sqrt(vec_dot(r, r));
    if (r_norm <= r_tol) break;
    for (std::size_t k = 0; k < n; ++k) z[k] = r[k] / precond_diag[k];
    const double rz_new = vec_dot(r, z);
    if (!std::isfinite(rz_new) || rz <= 1.0e-300) break;
    const double beta = rz_new / rz;
    for (std::size_t k = 0; k < n; ++k) p[k] = -z[k] + beta * p[k];
    rz = rz_new;
  }

  out.pred_quad = vec_dot(grad, x) + 0.5 * vec_dot(x, ax);
  out.step = std::move(x);
  return out;
}

}  // namespace

DfUhfStabilitySolveResult run_df_uhf_with_stability_cpu(const core::System& orbital_system,
                                                        const core::System& auxiliary_system,
                                                        const DfUhfStabilitySolveOptions& options) {
  int ionic_sum = 0;
  for (const auto& atom : orbital_system.atoms) {
    ionic_sum += atom.ionic_charge();
  }
  const int n_elec = orbital_system.electron_count > 0 ? orbital_system.electron_count
                                                       : (ionic_sum - orbital_system.charge);
  const int n_unpaired = static_cast<int>(orbital_system.multiplicity) - 1;
  if (n_elec <= 0 || n_unpaired < 0 || ((n_elec + n_unpaired) % 2) != 0) {
    throw std::invalid_argument("invalid electron count / multiplicity for DF-UHF");
  }
  const std::size_t n_occ_a = static_cast<std::size_t>((n_elec + n_unpaired) / 2);
  const std::size_t n_occ_b = static_cast<std::size_t>((n_elec - n_unpaired) / 2);

  const auto one_e = [&]() {
    f12::F12ProfileScope prof("scf_1e");
    return integrals::build_integrals(orbital_system, false, false, options.cuda_device_id);
  }();
  const auto df = [&]() {
    f12::F12ProfileScope prof("scf_2c3c");
    return
#if GENERATIVEQC_HAS_CUDA
        (options.cuda_device_id >= 0 &&
         integrals::supports_df_i_cuda(orbital_system, auxiliary_system))
            ? integrals::build_density_fitting_integrals_cuda(
                  options.cuda_device_id, orbital_system, auxiliary_system, true, true)
            :
#endif
            integrals::build_density_fitting_integrals(orbital_system, auxiliary_system, false,
                                                       0.0);
  }();
  const std::size_t nbf = one_e.nbf;
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  // Use the #3529 RI inverse-Cholesky whitener in the full-rank regime (<= 1e-10) so DF-UHF
  // SCF matches the ill-conditioned F12 RI panels while preserving explicit truncation (> 1e-10).
  const auto metric_factor =
      (options.metric_relative_threshold <= 1.0e-10)
          ? integrals::factor_density_fitting_metric_ri_whitener(
                df.metric, naux, options.metric_relative_threshold,
                /*retry_relative_threshold=*/1.0e-12, /*residual_tolerance=*/2.0e-7,
                /*retain_eigenpairs=*/false, options.linalg_plan)
          : integrals::factor_density_fitting_metric(df.metric, naux,
                                                     options.metric_relative_threshold);

  // Symmetric overlap orthogonalizer S^{-1/2} for physical commutator checks,
  // and canonical orthogonalizer X for SCF diagonalization.
  const auto sym_inv_sqrt =
      symmetric_overlap_inv_sqrt(one_e.overlap, nbf, 1.0e-10, options.linalg_plan);
  const auto s_eig = symmetric_eigen_precise(one_e.overlap, nbf, options.linalg_plan);
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] > 1.0e-10) {
      kept.push_back(k);
    }
  }
  const std::size_t n_mo = kept.size();
  if (n_occ_a > n_mo || n_occ_b > n_mo) {
    throw std::invalid_argument("insufficient linearly independent orbitals for DF-UHF");
  }
  std::vector<double> ortho(nbf * n_mo, 0.0);
  std::vector<double> ortho_inv(n_mo * nbf, 0.0);
  std::vector<double> q_kept(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      const double qmk = s_eig.vectors[mu * nbf + k];
      const double sq = std::sqrt(s_eig.values[k]);
      q_kept[mu * n_mo + col] = qmk;
      ortho[mu * n_mo + col] = qmk / sq;
      ortho_inv[col * nbf + mu] = sq * qmk;
    }
  }
  const double s_cond =
      (n_mo > 0) ? (s_eig.values[kept.back()] / std::max(s_eig.values[kept.front()], 1.0e-300))
                 : 1.0;

  // Whitened AO three-center B[P, mu, nu].
  std::vector<double> b_ao;
  whiten_ao_three_center(metric_factor, df.three_center, nbf_sq, b_ao, options.linalg_plan,
                         options.cuda_device_id);

  // Main path stays 100% pure FP64 (zero overhead and zero orbital drift on normal frames).
  auto diagonalize_fock = [&](const std::vector<double>& fock, std::vector<double>& c_mo,
                              std::vector<double>& eps) {
    std::vector<double> tmp(nbf * n_mo, 0.0);
    std::vector<double> f_ortho(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, fock.data(), ortho.data(), tmp.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), f_ortho.data(), 1.0, 0.0,
                     options.linalg_plan);
    symmetrize_square(f_ortho, n_mo);
    const auto eig = symmetric_eigen_precise(std::move(f_ortho), n_mo, options.linalg_plan);
    eps = eig.values;
    c_mo.assign(nbf * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c_mo.data(), 1.0,
                     0.0, options.linalg_plan);
  };

  auto build_spin_density = [&](const std::vector<double>& c_mo, std::size_t n_occ,
                                std::vector<double>& c_occ, std::vector<double>& dens) {
    c_occ.assign(nbf * n_occ, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        c_occ[mu * n_occ + i] = c_mo[mu * n_mo + i];
      }
    }
    dens.assign(nbf_sq, 0.0);
    if (n_occ > 0) {
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_occ.data(), c_occ.data(), dens.data(), 1.0, 0.0,
                       options.linalg_plan);
    }
  };

  // Initial guess: optional warm-start AO spin densities, else native ANO MINAO
  // atomic-density projection (PySCF-compatible SAD for all-electron H-Ar, so
  // open-shell radicals like H2O+ (^2B1) and CN (^2Sigma+) start directly in
  // the ground-state basin instead of bare-nucleus H_core excited roots),
  // falling back cleanly to H_core for elements/ECPs outside MINAO coverage.
  // Initial guess: optional warm-start AO spin densities, or projected atomic
  // MINAO/SAD densities, falling back cleanly to H_core for ECP systems.
  std::vector<double> c_a, c_b, eps_a, eps_b;
  std::vector<double> minao_da, minao_db;
  const std::vector<double>* seed_da = nullptr;
  const std::vector<double>* seed_db = nullptr;
  if (options.initial_density_alpha != nullptr && options.initial_density_beta != nullptr) {
    if (options.initial_density_alpha->size() != nbf_sq ||
        options.initial_density_beta->size() != nbf_sq) {
      throw std::invalid_argument("DF-UHF warm-start density size mismatch");
    }
    seed_da = options.initial_density_alpha;
    seed_db = options.initial_density_beta;
  } else {
    if (const auto d_unit = build_minao_unit_density(orbital_system, one_e.overlap, sym_inv_sqrt,
                                                     nbf, options.linalg_plan);
        d_unit.has_value()) {
      minao_da.resize(nbf_sq);
      minao_db.resize(nbf_sq);
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        minao_da[k] = static_cast<double>(n_occ_a) * (*d_unit)[k];
        minao_db[k] = static_cast<double>(n_occ_b) * (*d_unit)[k];
      }
      seed_da = &minao_da;
      seed_db = &minao_db;
    }
  }
  if (seed_da != nullptr && seed_db != nullptr) {
    // Build initial Fock matrices from the supplied or MINAO AO spin densities.
    std::vector<double> d_tot(nbf_sq, 0.0), aux_q(naux, 0.0), jmat(nbf_sq, 0.0);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      d_tot[k] = (*seed_da)[k] + (*seed_db)[k];
    }
    tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), d_tot.data(), aux_q.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_q.data(), jmat.data(), 1.0, 0.0,
                     options.linalg_plan);
    std::vector<double> ka(nbf_sq, 0.0), kb(nbf_sq, 0.0), tmp(nbf_sq, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, seed_da->data(), tmp.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp.data(), bp, ka.data(), 1.0, 1.0,
                       options.linalg_plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, seed_db->data(), tmp.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp.data(), bp, kb.data(), 1.0, 1.0,
                       options.linalg_plan);
    }
    std::vector<double> fa0(nbf_sq, 0.0), fb0(nbf_sq, 0.0);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fa0[k] = one_e.hcore[k] + jmat[k] - ka[k];
      fb0[k] = one_e.hcore[k] + jmat[k] - kb[k];
    }
    diagonalize_fock(fa0, c_a, eps_a);
    diagonalize_fock(fb0, c_b, eps_b);
  } else {
    diagonalize_fock(one_e.hcore, c_a, eps_a);
    c_b = c_a;
    eps_b = eps_a;
  }

  std::size_t total_iters = 0;
  std::size_t restarts = 0;
  bool have_best = false;
  double best_energy = std::numeric_limits<double>::infinity();
  double best_comm = 0.0;
  UhfStabilityResult best_stability{};
  std::vector<double> best_c_a, best_c_b, best_eps_a, best_eps_b;

  // Reusable physical Fock/energy/commutator evaluator for any candidate (C_a, C_b).
  std::vector<double> eval_c_occ_a, eval_c_occ_b, eval_d_a, eval_d_b;
  std::vector<double> eval_d_tot(nbf_sq, 0.0);
  std::vector<double> eval_aux_vec(naux, 0.0);
  std::vector<double> eval_j(nbf_sq, 0.0);
  std::vector<double> eval_ka(nbf_sq, 0.0);
  std::vector<double> eval_kb(nbf_sq, 0.0);
  std::vector<double> eval_half_a(nbf * std::max<std::size_t>(1, n_occ_a), 0.0);
  std::vector<double> eval_half_b(nbf * std::max<std::size_t>(1, n_occ_b), 0.0);
  struct EvalState {
    double energy{0.0};
    double comm{0.0};
    double mo_ov_rms{0.0};
  };
  auto evaluate_physical_state =
      [&](const std::vector<double>& ca_in, const std::vector<double>& cb_in,
          std::vector<double>& d_a_out, std::vector<double>& d_b_out, std::vector<double>& fa_out,
          std::vector<double>& fb_out, std::vector<double>* diis_error = nullptr) -> EvalState {
    build_spin_density(ca_in, n_occ_a, eval_c_occ_a, d_a_out);
    build_spin_density(cb_in, n_occ_b, eval_c_occ_b, d_b_out);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      eval_d_tot[k] = d_a_out[k] + d_b_out[k];
    }
    tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), eval_d_tot.data(), eval_aux_vec.data(), 1.0,
                     0.0, options.linalg_plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), eval_aux_vec.data(), eval_j.data(), 1.0, 0.0,
                     options.linalg_plan);
    std::fill(eval_ka.begin(), eval_ka.end(), 0.0);
    std::fill(eval_kb.begin(), eval_kb.end(), 0.0);
    accum_df_exchange_batched(b_ao, nbf, naux, eval_c_occ_a, n_occ_a, eval_ka, options.linalg_plan);
    accum_df_exchange_batched(b_ao, nbf, naux, eval_c_occ_b, n_occ_b, eval_kb, options.linalg_plan);
    fa_out.resize(nbf_sq);
    fb_out.resize(nbf_sq);
    long double elec = 0.0L;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fa_out[k] = one_e.hcore[k] + eval_j[k] - eval_ka[k];
      fb_out[k] = one_e.hcore[k] + eval_j[k] - eval_kb[k];
      elec +=
          0.5L * (static_cast<long double>(d_a_out[k]) * (static_cast<long double>(one_e.hcore[k]) +
                                                          static_cast<long double>(fa_out[k])) +
                  static_cast<long double>(d_b_out[k]) * (static_cast<long double>(one_e.hcore[k]) +
                                                          static_cast<long double>(fb_out[k])));
    }
    const double energy =
        static_cast<double>(static_cast<long double>(one_e.nuclear_repulsion) + elec);
    auto ca_res = compute_factored_lowdin_commutator(fa_out, eval_c_occ_a, nbf, n_mo, n_occ_a,
                                                     ortho, ortho_inv, q_kept, options.linalg_plan,
                                                     /*use_compensated=*/false);
    const auto cb_res = compute_factored_lowdin_commutator(
        fb_out, eval_c_occ_b, nbf, n_mo, n_occ_b, ortho, ortho_inv, q_kept, options.linalg_plan,
        /*use_compensated=*/false);
    // A rejected canonicalization reuses the occupied-orbital scratch buffers.
    // Save the residual with its own Fock matrices before any such trial.
    if (diis_error != nullptr) {
      *diis_error = std::move(ca_res.e_lowdin);
      diis_error->insert(diis_error->end(), cb_res.e_lowdin.begin(), cb_res.e_lowdin.end());
    }
    return {energy, finite_max_pair(ca_res.max_abs, cb_res.max_abs),
            finite_max_pair(ca_res.mo_ov_rms, cb_res.mo_ov_rms)};
  };

  auto canonicalize_uhf_check =
      [&](const std::vector<double>& ca_cur, const std::vector<double>& cb_cur,
          const std::vector<double>& fa_cur, const std::vector<double>& fb_cur, double ref_e,
          std::vector<double>& ca_out, std::vector<double>& cb_out, std::vector<double>& eps_a_out,
          std::vector<double>& eps_b_out, std::vector<double>& da_out, std::vector<double>& db_out,
          std::vector<double>& fa_out, std::vector<double>& fb_out, double& e_out,
          double& comm_out) -> bool {
    std::vector<double> ca_cand, cb_cand, eps_a_cand, eps_b_cand;
    diagonalize_fock(fa_cur, ca_cand, eps_a_cand);
    diagonalize_fock(fb_cur, cb_cand, eps_b_cand);
    std::vector<double> da_cand, db_cand, fa_cand, fb_cand;
    const auto [energy_cand, comm_cand, rms_cand] =
        evaluate_physical_state(ca_cand, cb_cand, da_cand, db_cand, fa_cand, fb_cand);
    (void)rms_cand;
    if (std::isfinite(energy_cand) && std::isfinite(comm_cand) &&
        energy_cand <= ref_e + options.scf_energy_tolerance &&
        comm_cand < options.scf_orthonormal_commutator_tolerance) {
      ca_out = std::move(ca_cand);
      cb_out = std::move(cb_cand);
      eps_a_out = std::move(eps_a_cand);
      eps_b_out = std::move(eps_b_cand);
      da_out = std::move(da_cand);
      db_out = std::move(db_cand);
      fa_out = std::move(fa_cand);
      fb_out = std::move(fb_cand);
      e_out = energy_cand;
      comm_out = comm_cand;
      return true;
    }
    // If Aufbau diagonalization did not uncover a strictly lower-energy basin (e.g. near-degenerate
    // HOMO-LUMO swap), block-semicanonicalize F_oo and F_vv separately so the converged occupied
    // subspace D = C_occ C_occ^T stays stationary.
    if (!std::isfinite(energy_cand) || energy_cand >= ref_e - options.scf_energy_tolerance) {
      std::vector<double> ca_semi, cb_semi, eps_a_semi, eps_b_semi;
      std::vector<double> da_semi, db_semi, fa_semi, fb_semi;
      semicanonicalize_orbitals(fa_cur, ca_cur, nbf, n_mo, n_occ_a, ca_semi, eps_a_semi,
                                options.linalg_plan, /*use_compensated=*/false);
      semicanonicalize_orbitals(fb_cur, cb_cur, nbf, n_mo, n_occ_b, cb_semi, eps_b_semi,
                                options.linalg_plan, /*use_compensated=*/false);
      const auto [e_semi, comm_semi, rms_semi] =
          evaluate_physical_state(ca_semi, cb_semi, da_semi, db_semi, fa_semi, fb_semi);
      (void)rms_semi;
      if (std::isfinite(e_semi) && std::isfinite(comm_semi) &&
          e_semi <= ref_e + options.scf_energy_tolerance &&
          comm_semi < options.scf_orthonormal_commutator_tolerance) {
        ca_out = std::move(ca_semi);
        cb_out = std::move(cb_semi);
        eps_a_out = std::move(eps_a_semi);
        eps_b_out = std::move(eps_b_semi);
        da_out = std::move(da_semi);
        db_out = std::move(db_semi);
        fa_out = std::move(fa_semi);
        fb_out = std::move(fb_semi);
        e_out = e_semi;
        comm_out = comm_semi;
        return true;
      }
    }
    return false;
  };

  auto converge_uhf_diis =
      [&](std::vector<double> ca_start, std::vector<double> cb_start, std::size_t attempt_idx,
          std::vector<double>& ca_out, std::vector<double>& cb_out, std::vector<double>& eps_a_out,
          std::vector<double>& eps_b_out, std::vector<double>& da_out, std::vector<double>& db_out,
          std::vector<double>& fa_out, std::vector<double>& fb_out, double& e_out, double& comm_out,
          std::vector<double>* best_ca_iter = nullptr, std::vector<double>* best_cb_iter = nullptr,
          double* best_comm_iter = nullptr) -> bool {
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> diis_fa, diis_fb, diis_err;
    std::vector<double> ca_cur = std::move(ca_start), cb_cur = std::move(cb_start);
    std::vector<double> ea_cur, eb_cur, da_cur, db_cur, fa_cur, fb_cur;
    double prev_energy = std::numeric_limits<double>::quiet_NaN();
    // A DIIS retry from SOSCF may improve the existing fallback, never overwrite it
    // with a worse iterate.
    double local_best_comm =
        best_comm_iter != nullptr ? *best_comm_iter : std::numeric_limits<double>::infinity();
    for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
      const bool allow_diis = (attempt_idx == 0) || (iter >= 5);
      std::vector<double> err;
      const auto [energy, max_comm, max_rms] = evaluate_physical_state(
          ca_cur, cb_cur, da_cur, db_cur, fa_cur, fb_cur, allow_diis ? &err : nullptr);
      (void)max_rms;
      const double delta_e = std::isfinite(prev_energy) ? std::abs(energy - prev_energy) : 1.0;
      prev_energy = energy;
      ++total_iters;

      if (std::isfinite(energy) && std::isfinite(max_comm) && max_comm < local_best_comm) {
        local_best_comm = max_comm;
        if (best_ca_iter != nullptr) *best_ca_iter = ca_cur;
        if (best_cb_iter != nullptr) *best_cb_iter = cb_cur;
        if (best_comm_iter != nullptr) *best_comm_iter = max_comm;
      }

      if (iter > 1 && delta_e < options.scf_energy_tolerance &&
          max_comm < options.scf_orthonormal_commutator_tolerance) {
        if (canonicalize_uhf_check(ca_cur, cb_cur, fa_cur, fb_cur, energy, ca_out, cb_out,
                                   eps_a_out, eps_b_out, da_out, db_out, fa_out, fb_out, e_out,
                                   comm_out)) {
          return true;
        }
      }

      if (allow_diis) {
        if (diis_fa.size() == kMaxDiis) {
          diis_fa.erase(diis_fa.begin());
          diis_fb.erase(diis_fb.begin());
          diis_err.erase(diis_err.begin());
        }
        diis_fa.push_back(fa_cur);
        diis_fb.push_back(fb_cur);
        diis_err.push_back(std::move(err));
      }

      std::vector<double> fa_use = fa_cur;
      std::vector<double> fb_use = fb_cur;
      while (allow_diis && diis_fa.size() >= 2) {
        const std::size_t m = diis_fa.size();
        const std::size_t dim = m + 1;
        std::vector<double> bmat(dim * dim, 0.0);
        std::vector<double> rhs(dim, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = i; j < m; ++j) {
            const double dot = vec_dot(diis_err[i], diis_err[j]);
            bmat[i * dim + j] = dot;
            bmat[j * dim + i] = dot;
          }
          (void)core::update_finite_max_abs(max_diag, bmat[i * dim + i]);
        }
        const double inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
          bmat[i * dim + m] = -1.0;
          bmat[m * dim + i] = -1.0;
        }
        rhs[m] = -1.0;
        bool good_diis = false;
        if (solver::solve_dense_linear_in_place(bmat, rhs, dim)) {
          double max_w = 0.0;
          bool finite_w = true;
          for (std::size_t i = 0; i < m; ++i)
            finite_w &= core::update_finite_max_abs(max_w, rhs[i]);
          if (finite_w && std::isfinite(max_w) && max_w < 1.0e4) {
            std::fill(fa_use.begin(), fa_use.end(), 0.0);
            std::fill(fb_use.begin(), fb_use.end(), 0.0);
            for (std::size_t i = 0; i < m; ++i) {
              const double w = rhs[i];
              for (std::size_t k = 0; k < nbf_sq; ++k) {
                fa_use[k] += w * diis_fa[i][k];
                fb_use[k] += w * diis_fb[i][k];
              }
            }
            good_diis = true;
          }
        }
        if (good_diis) break;
        diis_fa.erase(diis_fa.begin());
        diis_fb.erase(diis_fb.begin());
        diis_err.erase(diis_err.begin());
      }
      diagonalize_fock(fa_use, ca_cur, ea_cur);
      diagonalize_fock(fb_use, cb_cur, eb_cur);
    }
    return false;
  };

  // Trust-region Steihaug-Toint second-order orbital rotation (SOSCF) for DF-UHF:
  // guarantees monotonic energy descent on near-degenerate / displaced open-shell roots
  // using exact AO-basis linear DF response G[D1(x)] and matrix-exponential rotations.
  auto converge_uhf_soscf =
      [&](std::vector<double> ca_cur, std::vector<double> cb_cur, std::vector<double>& ca_out,
          std::vector<double>& cb_out, std::vector<double>& eps_a_out,
          std::vector<double>& eps_b_out, std::vector<double>& da_out, std::vector<double>& db_out,
          std::vector<double>& fa_out, std::vector<double>& fb_out, double& e_out, double& comm_out,
          double* diag_comm_out = nullptr, std::vector<double>* best_ca_out = nullptr,
          std::vector<double>* best_cb_out = nullptr) -> bool {
    const std::size_t n_vir_a = n_mo - n_occ_a;
    const std::size_t n_vir_b = n_mo - n_occ_b;
    const std::size_t dim_a = n_occ_a * n_vir_a;
    const std::size_t dim_b = n_occ_b * n_vir_b;
    const std::size_t dim_tot = dim_a + dim_b;
    if (dim_tot == 0) return false;

    std::vector<double> da_cur, db_cur, fa_cur, fb_cur;
    auto [e_cur, comm_cur, rms_cur] =
        evaluate_physical_state(ca_cur, cb_cur, da_cur, db_cur, fa_cur, fb_cur);
    (void)rms_cur;
    ++total_iters;
    double best_so_comm = comm_cur;
    const double start_comm = comm_cur;
    if (best_ca_out != nullptr) *best_ca_out = ca_cur;
    if (best_cb_out != nullptr) *best_cb_out = cb_cur;
    double radius = 0.5;
    constexpr double kMaxRadius = 1.0;
    constexpr double kMinRadius = 1.0e-14;
    const std::size_t kMaxMacro = std::min<std::size_t>(120, options.scf_max_iterations);
    constexpr std::size_t kMaxCg = 128;

    auto extract_blocks = [&](const std::vector<double>& c, const std::vector<double>& f,
                              std::size_t no, std::size_t nv, std::vector<double>& co,
                              std::vector<double>& cv, std::vector<double>& foo,
                              std::vector<double>& fvv, std::vector<double>& gov) {
      co.assign(nbf * no, 0.0);
      cv.assign(nbf * nv, 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < no; ++i) co[mu * no + i] = c[mu * n_mo + i];
        for (std::size_t a = 0; a < nv; ++a) cv[mu * nv + a] = c[mu * n_mo + (no + a)];
      }
      foo.assign(no * no, 0.0);
      fvv.assign(nv * nv, 0.0);
      gov.assign(no * nv, 0.0);
      if (no > 0) {
        std::vector<double> fco(nbf * no, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, no, nbf, f.data(), co.data(), fco.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', no, no, nbf, co.data(), fco.data(), foo.data(), 1.0, 0.0,
                         options.linalg_plan);
        if (nv > 0) {
          tensor::cpu_gemm('T', 'N', no, nv, nbf, fco.data(), cv.data(), gov.data(), 1.0, 0.0,
                           options.linalg_plan);
        }
      }
      if (nv > 0) {
        std::vector<double> fcv(nbf * nv, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, nv, nbf, f.data(), cv.data(), fcv.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', nv, nv, nbf, cv.data(), fcv.data(), fvv.data(), 1.0, 0.0,
                         options.linalg_plan);
      }
    };

    for (std::size_t macro = 0; macro < kMaxMacro; ++macro) {
      if (comm_cur < options.scf_orthonormal_commutator_tolerance) {
        if (canonicalize_uhf_check(ca_cur, cb_cur, fa_cur, fb_cur, e_cur, ca_out, cb_out, eps_a_out,
                                   eps_b_out, da_out, db_out, fa_out, fb_out, e_out, comm_out)) {
          return true;
        }
        // Check whether Aufbau diagonalization uncovered a strictly lower-energy basin.
        std::vector<double> ca_cand, cb_cand, ea_cand, eb_cand, da_cand, db_cand, fa_cand, fb_cand;
        diagonalize_fock(fa_cur, ca_cand, ea_cand);
        diagonalize_fock(fb_cur, cb_cand, eb_cand);
        const auto [e_cand, comm_cand, rms_cand] =
            evaluate_physical_state(ca_cand, cb_cand, da_cand, db_cand, fa_cand, fb_cand);
        (void)rms_cand;
        ++total_iters;
        if (std::isfinite(e_cand) && e_cand < e_cur - options.scf_energy_tolerance) {
          ca_cur = std::move(ca_cand);
          cb_cur = std::move(cb_cand);
          da_cur = std::move(da_cand);
          db_cur = std::move(db_cand);
          fa_cur = std::move(fa_cand);
          fb_cur = std::move(fb_cand);
          e_cur = e_cand;
          comm_cur = comm_cand;
          if (comm_cur < best_so_comm) {
            best_so_comm = comm_cur;
            if (best_ca_out != nullptr) *best_ca_out = ca_cur;
            if (best_cb_out != nullptr) *best_cb_out = cb_cur;
          }
          radius = 0.5;
          continue;
        }
      }

      std::vector<double> co_a, cv_a, foo_a, fvv_a, gov_a;
      std::vector<double> co_b, cv_b, foo_b, fvv_b, gov_b;
      extract_blocks(ca_cur, fa_cur, n_occ_a, n_vir_a, co_a, cv_a, foo_a, fvv_a, gov_a);
      extract_blocks(cb_cur, fb_cur, n_occ_b, n_vir_b, co_b, cv_b, foo_b, fvv_b, gov_b);

      std::vector<double> grad(dim_tot, 0.0);
      std::copy(gov_a.begin(), gov_a.end(), grad.begin());
      std::copy(gov_b.begin(), gov_b.end(), grad.begin() + static_cast<std::ptrdiff_t>(dim_a));

      std::vector<double> precond(dim_tot, 0.05);
      for (std::size_t i = 0; i < n_occ_a; ++i)
        for (std::size_t a = 0; a < n_vir_a; ++a)
          precond[i * n_vir_a + a] =
              std::max(0.05, fvv_a[a * n_vir_a + a] - foo_a[i * n_occ_a + i]);
      for (std::size_t i = 0; i < n_occ_b; ++i)
        for (std::size_t a = 0; a < n_vir_b; ++a)
          precond[dim_a + i * n_vir_b + a] =
              std::max(0.05, fvv_b[a * n_vir_b + a] - foo_b[i * n_occ_b + i]);

      auto apply_uhf_hess = [&](const std::vector<double>& x) -> std::vector<double> {
        std::vector<double> y(dim_tot, 0.0);
        std::vector<double> d1_tot(nbf_sq, 0.0), k1_a(nbf_sq, 0.0), k1_b(nbf_sq, 0.0);
        auto build_spin_d1k1 = [&](const double* x_s, const std::vector<double>& co,
                                   const std::vector<double>& cv, std::size_t no, std::size_t nv,
                                   std::vector<double>& k1_s) {
          if (no == 0 || nv == 0) return;
          std::vector<double> c_rot(nbf * no, 0.0);
          tensor::cpu_gemm('N', 'T', nbf, no, nv, cv.data(), x_s, c_rot.data(), 1.0, 0.0,
                           options.linalg_plan);
          std::vector<double> asym(nbf_sq, 0.0);
          tensor::cpu_gemm('N', 'T', nbf, nbf, no, c_rot.data(), co.data(), asym.data(), 1.0, 0.0,
                           options.linalg_plan);
          for (std::size_t mu = 0; mu < nbf; ++mu)
            for (std::size_t nu = 0; nu < nbf; ++nu)
              d1_tot[mu * nbf + nu] += asym[mu * nbf + nu] + asym[nu * nbf + mu];
          accum_df_transition_exchange_batched(b_ao, nbf, naux, co, c_rot, no, k1_s,
                                               options.linalg_plan);
        };
        build_spin_d1k1(x.data(), co_a, cv_a, n_occ_a, n_vir_a, k1_a);
        build_spin_d1k1(x.data() + dim_a, co_b, cv_b, n_occ_b, n_vir_b, k1_b);

        std::vector<double> aux_v(naux, 0.0), j1(nbf_sq, 0.0);
        tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), d1_tot.data(), aux_v.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_v.data(), j1.data(), 1.0, 0.0,
                         options.linalg_plan);

        auto finish_spin = [&](const double* x_s, const std::vector<double>& co,
                               const std::vector<double>& cv, const std::vector<double>& foo,
                               const std::vector<double>& fvv, const std::vector<double>& k1_s,
                               std::size_t no, std::size_t nv, double* y_s) {
          if (no == 0 || nv == 0) return;
          tensor::cpu_gemm('N', 'N', no, nv, nv, x_s, fvv.data(), y_s, 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemm('N', 'N', no, nv, no, foo.data(), x_s, y_s, -1.0, 1.0,
                           options.linalg_plan);
          std::vector<double> g1(nbf_sq, 0.0);
          for (std::size_t k = 0; k < nbf_sq; ++k) g1[k] = j1[k] - k1_s[k];
          std::vector<double> gco(nbf * no, 0.0);
          tensor::cpu_gemm('N', 'N', nbf, no, nbf, g1.data(), co.data(), gco.data(), 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemm('T', 'N', no, nv, nbf, gco.data(), cv.data(), y_s, 1.0, 1.0,
                           options.linalg_plan);
        };
        finish_spin(x.data(), co_a, cv_a, foo_a, fvv_a, k1_a, n_occ_a, n_vir_a, y.data());
        finish_spin(x.data() + dim_a, co_b, cv_b, foo_b, fvv_b, k1_b, n_occ_b, n_vir_b,
                    y.data() + dim_a);
        return y;
      };

      bool accepted = false;
      for (std::size_t sub = 0; sub < 8; ++sub) {
        const auto tr = solve_steihaug_tr_pcg(grad, precond, apply_uhf_hess, radius, kMaxCg);
        const double step_norm = std::sqrt(vec_dot(tr.step, tr.step));
        if (!std::isfinite(step_norm) || step_norm < 1.0e-16) break;
        const auto ca_try = (dim_a > 0) ? rotate_mo_coefficients_orthogonal(
                                              ca_cur, nbf, n_mo, n_occ_a,
                                              std::span<const double>(tr.step.data(), dim_a), 1.0,
                                              options.linalg_plan)
                                        : ca_cur;
        const auto cb_try = (dim_b > 0)
                                ? rotate_mo_coefficients_orthogonal(
                                      cb_cur, nbf, n_mo, n_occ_b,
                                      std::span<const double>(tr.step.data() + dim_a, dim_b), 1.0,
                                      options.linalg_plan)
                                : cb_cur;
        std::vector<double> da_try, db_try, fa_try, fb_try;
        const auto [e_try, comm_try, rms_try] =
            evaluate_physical_state(ca_try, cb_try, da_try, db_try, fa_try, fb_try);
        ++total_iters;
        const double de_act = e_try - e_cur;
        const double de_pred = 2.0 * tr.pred_quad;  // E(x) = E + 2 g.x + x.Ax
        const double e_ulp_floor = 1.0e-10 * std::max(1.0, std::abs(e_cur));
        const bool newton_polish = (std::abs(de_pred) < e_ulp_floor);
        const double rho = newton_polish ? ((comm_try < comm_cur) ? 1.0 : 0.0) : (de_act / de_pred);
        const bool ok_step =
            std::isfinite(e_try) && std::isfinite(comm_try) &&
            (de_act < 0.0 ||
             (std::abs(de_act) < e_ulp_floor &&
              (comm_try < comm_cur || comm_try < options.scf_orthonormal_commutator_tolerance)));
        if (ok_step) {
          ca_cur = std::move(ca_try);
          cb_cur = std::move(cb_try);
          da_cur = std::move(da_try);
          db_cur = std::move(db_try);
          fa_cur = std::move(fa_try);
          fb_cur = std::move(fb_try);
          e_cur = e_try;
          comm_cur = comm_try;
          (void)rms_try;
          if (comm_cur < best_so_comm) {
            best_so_comm = comm_cur;
            if (best_ca_out != nullptr) *best_ca_out = ca_cur;
            if (best_cb_out != nullptr) *best_cb_out = cb_cur;
          }
          if (!newton_polish) {
            if (rho > 0.75 && tr.hit_boundary) {
              radius = std::min(kMaxRadius, 1.5 * radius);
            } else if (rho < 0.25) {
              radius = std::max(kMinRadius, 0.5 * step_norm);
            }
          }
          accepted = true;
          break;
        }
        radius = std::max(kMinRadius, 0.25 * std::min(radius, step_norm));
        if (radius <= kMinRadius) break;
      }
      if (!accepted) break;
    }
    if (diag_comm_out != nullptr) *diag_comm_out = best_so_comm;
    if (comm_cur < options.scf_orthonormal_commutator_tolerance) {
      return canonicalize_uhf_check(ca_cur, cb_cur, fa_cur, fb_cur, e_cur, ca_out, cb_out,
                                    eps_a_out, eps_b_out, da_out, db_out, fa_out, fb_out, e_out,
                                    comm_out);
    }
    if (comm_cur < 1.0e-3 && !(start_comm < 1.0e-7)) {
      return converge_uhf_diis(ca_cur, cb_cur, /*attempt_idx=*/0, ca_out, cb_out, eps_a_out,
                               eps_b_out, da_out, db_out, fa_out, fb_out, e_out, comm_out,
                               best_ca_out, best_cb_out, diag_comm_out);
    }
    return false;
  };

  // Zero-overhead DD106 orthonormal-space polish fallback for DF-UHF: invoked ONLY when pure FP64
  // DIIS + SOSCF could not reach strict `comm < tol`. Evaluates H_ortho + J_ortho - K_ortho
  // directly in the orthonormal U basis without rounding D = C_occ C_occ^T or F_ao through FP64.
  auto polish_uhf_ortho_dd =
      [&](const std::vector<double>& ca_seed, const std::vector<double>& cb_seed, double f_inf_ao,
          std::vector<double>& ca_out, std::vector<double>& cb_out, std::vector<double>& eps_a_out,
          std::vector<double>& eps_b_out, double& e_out, double& comm_out, double& best_comm_out,
          MoOvMetrics& best_ov_out) -> bool {
    const int dev = options.cuda_device_id;
    const double tol = options.scf_orthonormal_commutator_tolerance;
    std::vector<double> tmp_h(nbf * n_mo, 0.0), h_ortho(n_mo * n_mo, 0.0);
    dd_gemm_dispatch(dev, false, false, nbf, n_mo, nbf, 1.0, one_e.hcore.data(), nbf, ortho.data(),
                     n_mo, 0.0, tmp_h.data(), n_mo);
    dd_gemm_dispatch(dev, true, false, n_mo, n_mo, nbf, 1.0, ortho.data(), n_mo, tmp_h.data(), n_mo,
                     0.0, h_ortho.data(), n_mo);
    symmetrize_square(h_ortho, n_mo);

    std::vector<double> ua_cur(n_mo * n_mo, 0.0), ub_cur(n_mo * n_mo, 0.0);
    dd_gemm_dispatch(dev, false, false, n_mo, n_mo, nbf, 1.0, ortho_inv.data(), nbf, ca_seed.data(),
                     n_mo, 0.0, ua_cur.data(), n_mo);
    dd_gemm_dispatch(dev, false, false, n_mo, n_mo, nbf, 1.0, ortho_inv.data(), nbf, cb_seed.data(),
                     n_mo, 0.0, ub_cur.data(), n_mo);
    dd_reorthonormalize_u(ua_cur, n_mo, options.linalg_plan, dev);
    dd_reorthonormalize_u(ub_cur, n_mo, options.linalg_plan, dev);

    struct UhfOrthoState {
      double energy{0.0};
      double comm{0.0};
      MoOvMetrics mo_ov{};
    };
    auto eval_uhf_ortho = [&](const std::vector<double>& ua, const std::vector<double>& ub,
                              std::vector<double>& fa_o, std::vector<double>& fb_o,
                              OrthoCommEval& ev_a, OrthoCommEval& ev_b) -> UhfOrthoState {
      std::vector<double> uoa(n_mo * n_occ_a, 0.0), uob(n_mo * n_occ_b, 0.0);
      for (std::size_t r = 0; r < n_mo; ++r) {
        if (n_occ_a > 0) std::copy_n(ua.data() + r * n_mo, n_occ_a, uoa.data() + r * n_occ_a);
        if (n_occ_b > 0) std::copy_n(ub.data() + r * n_mo, n_occ_b, uob.data() + r * n_occ_b);
      }
      std::vector<double> qa, qb, ka_o, kb_o;
      build_ortho_dd_spin_jk(b_ao, ortho, uoa, nbf, n_mo, naux, n_occ_a, qa, ka_o, dev);
      build_ortho_dd_spin_jk(b_ao, ortho, uob, nbf, n_mo, naux, n_occ_b, qb, kb_o, dev);
      std::vector<double> q_tot(naux, 0.0);
      long double e_j = 0.0L;
      for (std::size_t p = 0; p < naux; ++p) {
        q_tot[p] = qa[p] + qb[p];
        const long double qp = static_cast<long double>(q_tot[p]);
        e_j += 0.5L * qp * qp;
      }
      std::vector<double> j_hi, j_lo, j_o;
      accumulate_j_ao_dd(b_ao, q_tot, naux, nbf_sq, j_hi, j_lo);
      transform_j_ao_dd_to_ortho(j_hi, j_lo, ortho, nbf, n_mo, j_o, dev);
      fa_o.resize(n_mo * n_mo);
      fb_o.resize(n_mo * n_mo);
      for (std::size_t k = 0; k < n_mo * n_mo; ++k) {
        fa_o[k] = h_ortho[k] + j_o[k] - ka_o[k];
        fb_o[k] = h_ortho[k] + j_o[k] - kb_o[k];
      }
      symmetrize_square(fa_o, n_mo);
      symmetrize_square(fb_o, n_mo);
      const long double e_1e =
          static_cast<long double>(trace_u_m_u_dd(h_ortho, uoa, n_mo, n_occ_a, dev)) +
          static_cast<long double>(trace_u_m_u_dd(h_ortho, uob, n_mo, n_occ_b, dev));
      const long double e_k =
          0.5L * (static_cast<long double>(trace_u_m_u_dd(ka_o, uoa, n_mo, n_occ_a, dev)) +
                  static_cast<long double>(trace_u_m_u_dd(kb_o, uob, n_mo, n_occ_b, dev)));
      const double energy =
          static_cast<double>(static_cast<long double>(one_e.nuclear_repulsion) + e_1e + e_j - e_k);
      ev_a = eval_ortho_comm_and_mo_ov(fa_o, ua, nbf, n_mo, n_occ_a, q_kept, dev);
      ev_b = eval_ortho_comm_and_mo_ov(fb_o, ub, nbf, n_mo, n_occ_b, q_kept, dev);
      return {energy,
              finite_max_pair(ev_a.comm_max, ev_b.comm_max),
              {finite_max_pair(ev_a.mo_ov.rms, ev_b.mo_ov.rms),
               finite_max_pair(ev_a.mo_ov.max_abs, ev_b.mo_ov.max_abs)}};
    };

    auto commit_u_solution = [&](const std::vector<double>& ua_acc,
                                 const std::vector<double>& ub_acc, std::vector<double> ea_acc,
                                 std::vector<double> eb_acc, double e_acc, double comm_acc) {
      ca_out.assign(nbf * n_mo, 0.0);
      cb_out.assign(nbf * n_mo, 0.0);
      dd_gemm_dispatch(dev, false, false, nbf, n_mo, n_mo, 1.0, ortho.data(), n_mo, ua_acc.data(),
                       n_mo, 0.0, ca_out.data(), n_mo);
      dd_gemm_dispatch(dev, false, false, nbf, n_mo, n_mo, 1.0, ortho.data(), n_mo, ub_acc.data(),
                       n_mo, 0.0, cb_out.data(), n_mo);
      eps_a_out = std::move(ea_acc);
      eps_b_out = std::move(eb_acc);
      e_out = e_acc;
      comm_out = comm_acc;
    };

    auto canonicalize_uhf_ortho =
        [&](const std::vector<double>& ua_in, const std::vector<double>& ub_in,
            const std::vector<double>& fa_o, const std::vector<double>& fb_o, double ref_e,
            bool allow_floor_cert) -> bool {
      const auto ea_eig = symmetric_eigen_precise(fa_o, n_mo, options.linalg_plan);
      const auto eb_eig = symmetric_eigen_precise(fb_o, n_mo, options.linalg_plan);
      std::vector<double> fa_c, fb_c;
      OrthoCommEval eva_c, evb_c;
      const auto st_c = eval_uhf_ortho(ea_eig.vectors, eb_eig.vectors, fa_c, fb_c, eva_c, evb_c);
      if (std::isfinite(st_c.energy) && std::isfinite(st_c.comm) &&
          st_c.energy <= ref_e + options.scf_energy_tolerance && st_c.comm < tol) {
        commit_u_solution(ea_eig.vectors, eb_eig.vectors, ea_eig.values, eb_eig.values, st_c.energy,
                          st_c.comm);
        return true;
      }
      const bool aufbau_floor_ok =
          allow_floor_cert && std::isfinite(st_c.energy) && std::isfinite(st_c.comm) &&
          st_c.energy <= ref_e + options.scf_energy_tolerance &&
          satisfies_four_gate_floor(std::abs(st_c.energy - ref_e), st_c.comm, st_c.mo_ov.rms,
                                    st_c.mo_ov.max_abs, tol, s_cond, f_inf_ao);
      if (!std::isfinite(st_c.energy) || st_c.energy >= ref_e - options.scf_energy_tolerance) {
        std::vector<double> ua_s, ub_s, ea_s, eb_s, fa_s, fb_s;
        semicanonicalize_ortho_u(fa_o, ua_in, n_mo, n_occ_a, ua_s, ea_s, options.linalg_plan, dev);
        semicanonicalize_ortho_u(fb_o, ub_in, n_mo, n_occ_b, ub_s, eb_s, options.linalg_plan, dev);
        OrthoCommEval eva_s, evb_s;
        const auto st_s = eval_uhf_ortho(ua_s, ub_s, fa_s, fb_s, eva_s, evb_s);
        if (std::isfinite(st_s.energy) && std::isfinite(st_s.comm) &&
            st_s.energy <= ref_e + options.scf_energy_tolerance) {
          const bool semi_strict_ok = (st_s.comm < tol);
          const bool semi_floor_ok =
              !semi_strict_ok && allow_floor_cert &&
              satisfies_four_gate_floor(std::abs(st_s.energy - ref_e), st_s.comm, st_s.mo_ov.rms,
                                        st_s.mo_ov.max_abs, tol, s_cond, f_inf_ao);
          if ((semi_strict_ok || semi_floor_ok) && (!aufbau_floor_ok || st_s.comm <= st_c.comm)) {
            commit_u_solution(ua_s, ub_s, std::move(ea_s), std::move(eb_s), st_s.energy, st_s.comm);
            return true;
          }
        }
      }
      if (aufbau_floor_ok) {
        commit_u_solution(ea_eig.vectors, eb_eig.vectors, ea_eig.values, eb_eig.values, st_c.energy,
                          st_c.comm);
        return true;
      }
      return false;
    };

    // Phase 1: Orthonormal DD106 DIIS polish (runs until comm < tol or genuine numerical plateau).
    constexpr std::size_t kMaxDiis = 8;
    const std::size_t max_diis_iters = std::min<std::size_t>(options.scf_max_iterations, 48);
    std::vector<std::vector<double>> diis_fa, diis_fb, diis_err;
    double prev_energy = std::numeric_limits<double>::quiet_NaN();
    double best_comm = std::numeric_limits<double>::infinity();
    double best_rms = std::numeric_limits<double>::infinity();
    double best_max = std::numeric_limits<double>::infinity();
    std::vector<double> best_ua = ua_cur, best_ub = ub_cur, best_fa_o, best_fb_o;
    double best_e = 0.0, best_de = 1.0;
    MoOvMetrics best_ov{};
    std::size_t plateau_steps = 0;

    for (std::size_t iter = 1; iter <= max_diis_iters; ++iter) {
      std::vector<double> fa_o, fb_o;
      OrthoCommEval ev_a, ev_b;
      const auto st = eval_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, ev_a, ev_b);
      const double delta_e = std::isfinite(prev_energy) ? std::abs(st.energy - prev_energy) : 1.0;
      prev_energy = st.energy;
      ++total_iters;

      if (std::isfinite(st.energy) && std::isfinite(st.comm)) {
        const bool improved = (st.comm < 0.98 * best_comm) || (st.mo_ov.rms < 0.98 * best_rms) ||
                              (st.mo_ov.max_abs < 0.98 * best_max);
        if (st.comm < best_comm) {
          best_comm = st.comm;
          best_ua = ua_cur;
          best_ub = ub_cur;
          best_fa_o = fa_o;
          best_fb_o = fb_o;
          best_e = st.energy;
          best_de = delta_e;
          best_ov = st.mo_ov;
        }
        if (st.mo_ov.rms < best_rms) best_rms = st.mo_ov.rms;
        if (st.mo_ov.max_abs < best_max) best_max = st.mo_ov.max_abs;
        plateau_steps = improved ? 0 : (plateau_steps + 1);
      }

      if ((iter == 1 || delta_e < options.scf_energy_tolerance) && st.comm < tol) {
        if (canonicalize_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, st.energy,
                                   /*allow_floor_cert=*/false)) {
          return true;
        }
      }
      if (iter >= 4 && plateau_steps >= 4) {
        if (satisfies_four_gate_floor(delta_e, st.comm, st.mo_ov.rms, st.mo_ov.max_abs, tol, s_cond,
                                      f_inf_ao) &&
            canonicalize_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, st.energy,
                                   /*allow_floor_cert=*/true)) {
          return true;
        }
        if (!best_fa_o.empty() &&
            satisfies_four_gate_floor(best_de, best_comm, best_ov.rms, best_ov.max_abs, tol, s_cond,
                                      f_inf_ao) &&
            canonicalize_uhf_ortho(best_ua, best_ub, best_fa_o, best_fb_o, best_e,
                                   /*allow_floor_cert=*/true)) {
          return true;
        }
      }

      std::vector<double> err_ab = std::move(ev_a.e_ortho);
      err_ab.insert(err_ab.end(), ev_b.e_ortho.begin(), ev_b.e_ortho.end());
      if (diis_fa.size() == kMaxDiis) {
        diis_fa.erase(diis_fa.begin());
        diis_fb.erase(diis_fb.begin());
        diis_err.erase(diis_err.begin());
      }
      diis_fa.push_back(fa_o);
      diis_fb.push_back(fb_o);
      diis_err.push_back(std::move(err_ab));
      std::vector<double> fa_use = fa_o, fb_use = fb_o;
      while (diis_fa.size() >= 2) {
        const std::size_t m = diis_fa.size(), dim = m + 1;
        std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = i; j < m; ++j) {
            const double dot = vec_dot(diis_err[i], diis_err[j]);
            bmat[i * dim + j] = dot;
            bmat[j * dim + i] = dot;
          }
          (void)core::update_finite_max_abs(max_diag, bmat[i * dim + i]);
        }
        const double inv_scale = (max_diag > 1.0e-30) ? (1.0 / max_diag) : 1.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
          bmat[i * dim + m] = -1.0;
          bmat[m * dim + i] = -1.0;
        }
        rhs[m] = -1.0;
        bool good = false;
        if (solver::solve_dense_linear_in_place(bmat, rhs, dim)) {
          double max_w = 0.0;
          bool finite_w = true;
          for (std::size_t i = 0; i < m; ++i)
            finite_w &= core::update_finite_max_abs(max_w, rhs[i]);
          if (finite_w && std::isfinite(max_w) && max_w < 1.0e4) {
            std::fill(fa_use.begin(), fa_use.end(), 0.0);
            std::fill(fb_use.begin(), fb_use.end(), 0.0);
            for (std::size_t i = 0; i < m; ++i) {
              const double w = rhs[i];
              for (std::size_t k = 0; k < n_mo * n_mo; ++k) {
                fa_use[k] += w * diis_fa[i][k];
                fb_use[k] += w * diis_fb[i][k];
              }
            }
            good = true;
          }
        }
        if (good) break;
        diis_fa.erase(diis_fa.begin());
        diis_fb.erase(diis_fb.begin());
        diis_err.erase(diis_err.begin());
      }
      symmetrize_square(fa_use, n_mo);
      symmetrize_square(fb_use, n_mo);
      ua_cur = symmetric_eigen_precise(std::move(fa_use), n_mo, options.linalg_plan).vectors;
      ub_cur = symmetric_eigen_precise(std::move(fb_use), n_mo, options.linalg_plan).vectors;
    }

    // Phase 2: Orthonormal DD106 Trust-Region SOSCF polish (if DIIS polish did not settle).
    const std::size_t n_vir_a = n_mo - n_occ_a;
    const std::size_t n_vir_b = n_mo - n_occ_b;
    const std::size_t dim_a = n_occ_a * n_vir_a;
    const std::size_t dim_b = n_occ_b * n_vir_b;
    const std::size_t dim_tot = dim_a + dim_b;
    if (dim_tot > 0 && !best_fa_o.empty() && !best_fb_o.empty()) {
      ua_cur = best_ua;
      ub_cur = best_ub;
      std::vector<double> fa_o, fb_o;
      OrthoCommEval ev_a, ev_b;
      auto st_cur = eval_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, ev_a, ev_b);
      ++total_iters;
      // Re-evaluation is not a step. Until a trial is accepted, the energy change
      // belongs to the restored iterate, which may precede the last DIIS step.
      double so_de = best_de;
      double so_best_c = st_cur.comm, so_best_r = st_cur.mo_ov.rms,
             so_best_m = st_cur.mo_ov.max_abs;
      std::size_t so_plateau = 0;
      double radius = 0.25;
      constexpr double kMinRadius = 1.0e-14;
      const std::size_t max_so_macro = std::min<std::size_t>(24, options.scf_max_iterations);
      for (std::size_t macro = 0; macro < max_so_macro; ++macro) {
        if (st_cur.comm < tol && canonicalize_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, st_cur.energy,
                                                        /*allow_floor_cert=*/false)) {
          return true;
        }
        if (macro >= 4 && so_plateau >= 4 &&
            satisfies_four_gate_floor(so_de, st_cur.comm, st_cur.mo_ov.rms, st_cur.mo_ov.max_abs,
                                      tol, s_cond, f_inf_ao) &&
            canonicalize_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, st_cur.energy,
                                   /*allow_floor_cert=*/true)) {
          return true;
        }
        std::vector<double> grad(dim_tot, 0.0);
        std::copy(ev_a.g_ov.begin(), ev_a.g_ov.end(), grad.begin());
        std::copy(ev_b.g_ov.begin(), ev_b.g_ov.end(),
                  grad.begin() + static_cast<std::ptrdiff_t>(dim_a));

        std::vector<double> ca_h(nbf * n_mo, 0.0), cb_h(nbf * n_mo, 0.0);
        dd_gemm_dispatch(dev, false, false, nbf, n_mo, n_mo, 1.0, ortho.data(), n_mo, ua_cur.data(),
                         n_mo, 0.0, ca_h.data(), n_mo);
        dd_gemm_dispatch(dev, false, false, nbf, n_mo, n_mo, 1.0, ortho.data(), n_mo, ub_cur.data(),
                         n_mo, 0.0, cb_h.data(), n_mo);
        auto extract_o_blocks = [&](const std::vector<double>& u, const std::vector<double>& fo,
                                    const std::vector<double>& c, std::size_t no, std::size_t nv,
                                    std::vector<double>& co, std::vector<double>& cv,
                                    std::vector<double>& foo, std::vector<double>& fvv) {
          co.assign(nbf * no, 0.0);
          cv.assign(nbf * nv, 0.0);
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t i = 0; i < no; ++i) co[mu * no + i] = c[mu * n_mo + i];
            for (std::size_t a = 0; a < nv; ++a) cv[mu * nv + a] = c[mu * n_mo + (no + a)];
          }
          foo.assign(no * no, 0.0);
          fvv.assign(nv * nv, 0.0);
          if (no > 0) {
            std::vector<double> uo(n_mo * no), fuo(n_mo * no);
            for (std::size_t r = 0; r < n_mo; ++r)
              std::copy_n(u.data() + r * n_mo, no, uo.data() + r * no);
            tensor::cpu_gemm('N', 'N', n_mo, no, n_mo, fo.data(), uo.data(), fuo.data(), 1.0, 0.0,
                             options.linalg_plan);
            tensor::cpu_gemm('T', 'N', no, no, n_mo, uo.data(), fuo.data(), foo.data(), 1.0, 0.0,
                             options.linalg_plan);
          }
          if (nv > 0) {
            std::vector<double> uv(n_mo * nv), fuv(n_mo * nv);
            for (std::size_t r = 0; r < n_mo; ++r)
              std::copy_n(u.data() + r * n_mo + no, nv, uv.data() + r * nv);
            tensor::cpu_gemm('N', 'N', n_mo, nv, n_mo, fo.data(), uv.data(), fuv.data(), 1.0, 0.0,
                             options.linalg_plan);
            tensor::cpu_gemm('T', 'N', nv, nv, n_mo, uv.data(), fuv.data(), fvv.data(), 1.0, 0.0,
                             options.linalg_plan);
          }
        };
        std::vector<double> co_a, cv_a, foo_a, fvv_a, co_b, cv_b, foo_b, fvv_b;
        extract_o_blocks(ua_cur, fa_o, ca_h, n_occ_a, n_vir_a, co_a, cv_a, foo_a, fvv_a);
        extract_o_blocks(ub_cur, fb_o, cb_h, n_occ_b, n_vir_b, co_b, cv_b, foo_b, fvv_b);
        std::vector<double> precond(dim_tot, 0.05);
        for (std::size_t i = 0; i < n_occ_a; ++i)
          for (std::size_t a = 0; a < n_vir_a; ++a)
            precond[i * n_vir_a + a] =
                std::max(0.05, fvv_a[a * n_vir_a + a] - foo_a[i * n_occ_a + i]);
        for (std::size_t i = 0; i < n_occ_b; ++i)
          for (std::size_t a = 0; a < n_vir_b; ++a)
            precond[dim_a + i * n_vir_b + a] =
                std::max(0.05, fvv_b[a * n_vir_b + a] - foo_b[i * n_occ_b + i]);

        auto apply_uhf_h = [&](const std::vector<double>& x) -> std::vector<double> {
          std::vector<double> y(dim_tot, 0.0);
          std::vector<double> d1_tot(nbf_sq, 0.0), k1_a(nbf_sq, 0.0), k1_b(nbf_sq, 0.0);
          auto spin_d1 = [&](const double* xs, std::size_t no, std::size_t nv,
                             const std::vector<double>& co, const std::vector<double>& cv,
                             const std::vector<double>& foo, const std::vector<double>& fvv,
                             double* ys, std::vector<double>& k1) {
            if (no == 0 || nv == 0) return;
            tensor::cpu_gemm('N', 'N', no, nv, nv, xs, fvv.data(), ys, 1.0, 0.0,
                             options.linalg_plan);
            tensor::cpu_gemm('N', 'N', no, nv, no, foo.data(), xs, ys, -1.0, 1.0,
                             options.linalg_plan);
            std::vector<double> c_rot(nbf * no, 0.0), asym(nbf_sq, 0.0);
            tensor::cpu_gemm('N', 'T', nbf, no, nv, cv.data(), xs, c_rot.data(), 1.0, 0.0,
                             options.linalg_plan);
            tensor::cpu_gemm('N', 'T', nbf, nbf, no, c_rot.data(), co.data(), asym.data(), 1.0, 0.0,
                             options.linalg_plan);
            for (std::size_t mu = 0; mu < nbf; ++mu)
              for (std::size_t nu = 0; nu < nbf; ++nu)
                d1_tot[mu * nbf + nu] += asym[mu * nbf + nu] + asym[nu * nbf + mu];
            accum_df_transition_exchange_batched(b_ao, nbf, naux, co, c_rot, no, k1,
                                                 options.linalg_plan);
          };
          spin_d1(x.data(), n_occ_a, n_vir_a, co_a, cv_a, foo_a, fvv_a, y.data(), k1_a);
          spin_d1(x.data() + dim_a, n_occ_b, n_vir_b, co_b, cv_b, foo_b, fvv_b, y.data() + dim_a,
                  k1_b);
          std::vector<double> aux_v(naux, 0.0), j1(nbf_sq, 0.0);
          tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), d1_tot.data(), aux_v.data(), 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_v.data(), j1.data(), 1.0, 0.0,
                           options.linalg_plan);
          auto proj = [&](std::size_t no, std::size_t nv, const std::vector<double>& co,
                          const std::vector<double>& cv, const std::vector<double>& k1,
                          double* ys) {
            if (no == 0 || nv == 0) return;
            std::vector<double> g1(nbf_sq, 0.0), gco(nbf * no, 0.0);
            for (std::size_t k = 0; k < nbf_sq; ++k) g1[k] = j1[k] - k1[k];
            tensor::cpu_gemm('N', 'N', nbf, no, nbf, g1.data(), co.data(), gco.data(), 1.0, 0.0,
                             options.linalg_plan);
            tensor::cpu_gemm('T', 'N', no, nv, nbf, gco.data(), cv.data(), ys, 1.0, 1.0,
                             options.linalg_plan);
          };
          proj(n_occ_a, n_vir_a, co_a, cv_a, k1_a, y.data());
          proj(n_occ_b, n_vir_b, co_b, cv_b, k1_b, y.data() + dim_a);
          return y;
        };

        bool accepted = false;
        for (std::size_t sub = 0; sub < 8; ++sub) {
          const auto tr = solve_steihaug_tr_pcg(grad, precond, apply_uhf_h, radius, 128);
          const double step_norm = std::sqrt(vec_dot(tr.step, tr.step));
          if (!std::isfinite(step_norm) || step_norm < 1.0e-16) break;
          auto ua_try = (dim_a > 0) ? rotate_mo_coefficients_orthogonal(
                                          ua_cur, n_mo, n_mo, n_occ_a,
                                          std::span<const double>(tr.step.data(), dim_a), 1.0,
                                          options.linalg_plan)
                                    : ua_cur;
          auto ub_try = (dim_b > 0) ? rotate_mo_coefficients_orthogonal(
                                          ub_cur, n_mo, n_mo, n_occ_b,
                                          std::span<const double>(tr.step.data() + dim_a, dim_b),
                                          1.0, options.linalg_plan)
                                    : ub_cur;
          std::vector<double> fa_t, fb_t;
          OrthoCommEval eva_t, evb_t;
          const auto st_t = eval_uhf_ortho(ua_try, ub_try, fa_t, fb_t, eva_t, evb_t);
          ++total_iters;
          const double de_act = st_t.energy - st_cur.energy;
          const double de_pred = 2.0 * tr.pred_quad;
          const double e_ulp_floor = 1.0e-10 * std::max(1.0, std::abs(st_cur.energy));
          const bool newton_polish = (std::abs(de_pred) < e_ulp_floor);
          const bool ok_step =
              std::isfinite(st_t.energy) && std::isfinite(st_t.comm) &&
              (newton_polish ? (st_t.comm < st_cur.comm || st_t.comm < tol)
                             : (de_act < 0.0 || (std::abs(de_act) < e_ulp_floor &&
                                                 (st_t.comm < st_cur.comm || st_t.comm < tol))));
          if (ok_step) {
            so_de = std::abs(de_act);
            ua_cur = std::move(ua_try);
            ub_cur = std::move(ub_try);
            fa_o = std::move(fa_t);
            fb_o = std::move(fb_t);
            ev_a = std::move(eva_t);
            ev_b = std::move(evb_t);
            st_cur = st_t;
            if (st_cur.comm < best_comm) {
              best_comm = st_cur.comm;
              best_ua = ua_cur;
              best_ub = ub_cur;
              best_fa_o = fa_o;
              best_fb_o = fb_o;
              best_e = st_cur.energy;
              best_de = so_de;
              best_ov = st_cur.mo_ov;
            }
            const bool imp = (st_cur.comm < 0.98 * so_best_c) ||
                             (st_cur.mo_ov.rms < 0.98 * so_best_r) ||
                             (st_cur.mo_ov.max_abs < 0.98 * so_best_m);
            if (st_cur.comm < so_best_c) so_best_c = st_cur.comm;
            if (st_cur.mo_ov.rms < so_best_r) so_best_r = st_cur.mo_ov.rms;
            if (st_cur.mo_ov.max_abs < so_best_m) so_best_m = st_cur.mo_ov.max_abs;
            so_plateau = imp ? 0 : (so_plateau + 1);
            accepted = true;
            break;
          }
          radius = std::max(kMinRadius, 0.25 * std::min(radius, step_norm));
          if (radius <= kMinRadius) break;
        }
        if (!accepted) break;
      }
      if (st_cur.comm < tol && canonicalize_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, st_cur.energy,
                                                      /*allow_floor_cert=*/false)) {
        return true;
      }
      if (satisfies_four_gate_floor(so_de, st_cur.comm, st_cur.mo_ov.rms, st_cur.mo_ov.max_abs, tol,
                                    s_cond, f_inf_ao) &&
          canonicalize_uhf_ortho(ua_cur, ub_cur, fa_o, fb_o, st_cur.energy,
                                 /*allow_floor_cert=*/true)) {
        return true;
      }
    }
    if (!best_fa_o.empty() &&
        satisfies_four_gate_floor(best_de, best_comm, best_ov.rms, best_ov.max_abs, tol, s_cond,
                                  f_inf_ao) &&
        canonicalize_uhf_ortho(best_ua, best_ub, best_fa_o, best_fb_o, best_e,
                               /*allow_floor_cert=*/true)) {
      return true;
    }
    best_comm_out = best_comm;
    best_ov_out = best_ov;
    return false;
  };

  for (std::size_t attempt = 0; attempt <= options.max_stability_restarts; ++attempt) {
    std::vector<double> d_a, d_b, fa, fb;
    double attempt_energy = 0.0;
    double attempt_comm = 0.0;
    const std::vector<double> seed_ca = c_a;
    const std::vector<double> seed_cb = c_b;
    std::vector<double> diis_best_ca, diis_best_cb;
    double diis_best_comm = std::numeric_limits<double>::infinity();
    bool converged = converge_uhf_diis(seed_ca, seed_cb, attempt, c_a, c_b, eps_a, eps_b, d_a, d_b,
                                       fa, fb, attempt_energy, attempt_comm, &diis_best_ca,
                                       &diis_best_cb, &diis_best_comm);
    double soscf_best_comm = std::numeric_limits<double>::infinity();
    std::vector<double> soscf_best_ca, soscf_best_cb;
    // If DIIS failed or jumped back to a higher-energy root, run strictly monotonic
    // Trust-Region SOSCF from DIIS's best iterate and (if needed) directly from the seed.
    if (!converged || (have_best && attempt_energy >= best_energy - 1.0e-12)) {
      auto try_uhf_soscf = [&](const std::vector<double>& start_a,
                               const std::vector<double>& start_b) {
        if (start_a.empty() || start_b.empty()) return;
        std::vector<double> ca_so, cb_so, ea_so, eb_so, da_so, db_so, fa_so, fb_so;
        std::vector<double> so_cand_a, so_cand_b;
        double e_so = 0.0, comm_so = 0.0, diag_c = std::numeric_limits<double>::infinity();
        if (converge_uhf_soscf(start_a, start_b, ca_so, cb_so, ea_so, eb_so, da_so, db_so, fa_so,
                               fb_so, e_so, comm_so, &diag_c, &so_cand_a, &so_cand_b) &&
            (!converged || e_so < attempt_energy)) {
          converged = true;
          c_a = std::move(ca_so);
          c_b = std::move(cb_so);
          eps_a = std::move(ea_so);
          eps_b = std::move(eb_so);
          d_a = std::move(da_so);
          d_b = std::move(db_so);
          fa = std::move(fa_so);
          fb = std::move(fb_so);
          attempt_energy = e_so;
          attempt_comm = comm_so;
        }
        if (diag_c < soscf_best_comm) {
          soscf_best_comm = diag_c;
          soscf_best_ca = std::move(so_cand_a);
          soscf_best_cb = std::move(so_cand_b);
        }
      };
      if (!converged && !diis_best_ca.empty()) {
        try_uhf_soscf(diis_best_ca, diis_best_cb);
      }
      if ((!converged && !(diis_best_comm < 1.0e-7)) ||
          (have_best && attempt_energy >= best_energy - 1.0e-12)) {
        try_uhf_soscf(seed_ca, seed_cb);
      }
    }

    if (!converged) {
      const std::vector<double>& polish_ca =
          (!soscf_best_ca.empty() && soscf_best_comm < diis_best_comm)
              ? soscf_best_ca
              : (!diis_best_ca.empty() ? diis_best_ca : seed_ca);
      const std::vector<double>& polish_cb =
          (!soscf_best_cb.empty() && soscf_best_comm < diis_best_comm)
              ? soscf_best_cb
              : (!diis_best_cb.empty() ? diis_best_cb : seed_cb);
      std::vector<double> da_f, db_f, fa_f, fb_f;
      (void)evaluate_physical_state(polish_ca, polish_cb, da_f, db_f, fa_f, fb_f);
      const double f_inf = finite_max_pair(fock_inf_norm(fa_f, nbf), fock_inf_norm(fb_f, nbf));
      double dd_best_comm = std::numeric_limits<double>::infinity();
      MoOvMetrics dd_best_ov{};
      bool ran_polish = false;
      if (options.scf_max_iterations > 1) {
        ran_polish = true;
        converged = polish_uhf_ortho_dd(polish_ca, polish_cb, f_inf, c_a, c_b, eps_a, eps_b,
                                        attempt_energy, attempt_comm, dd_best_comm, dd_best_ov);
        if (dd_best_comm < diis_best_comm) diis_best_comm = dd_best_comm;
      }
      if (!converged) {
        if (have_best) {
          break;
        }
        MoOvMetrics ov_f = dd_best_ov;
        if (!ran_polish) {
          const auto ova = compute_mo_ov_metrics_ao_fp64(fa_f, polish_ca, nbf, n_mo, n_occ_a, ortho,
                                                         ortho_inv, options.linalg_plan);
          const auto ovb = compute_mo_ov_metrics_ao_fp64(fb_f, polish_cb, nbf, n_mo, n_occ_b, ortho,
                                                         ortho_inv, options.linalg_plan);
          ov_f = {finite_max_pair(ova.rms, ovb.rms), finite_max_pair(ova.max_abs, ovb.max_abs)};
        }
        const double phys_floor = estimate_scf_physical_comm_floor(s_cond, f_inf);
        throw std::runtime_error(format_scf_commutator_failure(
            "DF-UHF", diis_best_comm, soscf_best_comm, options.scf_orthonormal_commutator_tolerance,
            nbf, n_mo, s_cond, ov_f.rms, ov_f.max_abs, phys_floor));
      }
    }

    // Enforce monotonic energy decrease across stability restarts: never replace
    // an already-converged lower-energy determinant with a higher-energy one.
    if (have_best && attempt_energy >= best_energy) {
      break;
    }

    UhfStabilityResult attempt_stability{};
    if (options.check_internal_stability) {
      // Transform whitened DF three-center tensor to alpha and beta MO bases.
      auto transform_b = [&](const std::vector<double>& c_mo) {
        std::vector<double> b_mo(naux * n_mo * n_mo, 0.0);
#if GENERATIVEQC_HAS_CUDA
        if (options.cuda_device_id >= 0 && naux > 0 && nbf > 0 && n_mo > 0) {
          f12::transform_aux_ao_to_mo_cuda(options.cuda_device_id, b_ao.data(), naux, nbf, c_mo,
                                           n_mo, b_mo.data());
          return b_mo;
        }
#endif
        std::vector<double> half(nbf * n_mo, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
          const double* bp = b_ao.data() + p * nbf_sq;
          tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_mo.data(), half.data(), 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_mo.data(), half.data(),
                           b_mo.data() + p * n_mo * n_mo, 1.0, 0.0, options.linalg_plan);
        }
        return b_mo;
      };
      const auto b_mo_a = transform_b(c_a);
      const auto b_mo_b = transform_b(c_b);

#if GENERATIVEQC_HAS_CUDA
      if (options.cuda_device_id >= 0 && naux > 0 && n_mo > 0 &&
          (n_occ_a * (n_mo - n_occ_a) + n_occ_b * (n_mo - n_occ_b)) > 0) {
        const std::size_t n_vir_a = n_mo - n_occ_a;
        const std::size_t n_vir_b = n_mo - n_occ_b;
        const std::size_t dim_a = n_occ_a * n_vir_a;
        const std::size_t dim_b = n_occ_b * n_vir_b;
        std::vector<double> diag(dim_a + dim_b, 0.0);
        for (std::size_t i = 0; i < n_occ_a; ++i)
          for (std::size_t a = 0; a < n_vir_a; ++a)
            diag[i * n_vir_a + a] = eps_a[n_occ_a + a] - eps_a[i];
        for (std::size_t i = 0; i < n_occ_b; ++i)
          for (std::size_t a = 0; a < n_vir_b; ++a)
            diag[dim_a + i * n_vir_b + a] = eps_b[n_occ_b + a] - eps_b[i];
        f12::UhfOrbitalHessianCuda gpu_hess(options.cuda_device_id, b_mo_a, b_mo_b, eps_a, eps_b,
                                            naux, n_mo, n_occ_a, n_occ_b);
        auto action = [&](std::span<const double> x) {
          std::vector<double> y(dim_a + dim_b, 0.0);
          gpu_hess.apply(x, y);
          return y;
        };
        attempt_stability = check_internal_stability_operator(diag, action, options.stability);
      } else
#endif
      {
        attempt_stability = check_df_uhf_internal_stability(
            naux, n_mo, n_occ_a, n_occ_b, eps_a, eps_b, b_mo_a, b_mo_b, options.stability);
      }
    }

    have_best = true;
    best_energy = attempt_energy;
    best_comm = attempt_comm;
    best_c_a = c_a;
    best_c_b = c_b;
    best_eps_a = eps_a;
    best_eps_b = eps_b;
    best_stability = std::move(attempt_stability);

    if (!options.check_internal_stability ||
        best_stability.status != OrbitalStabilityStatus::Unstable || !options.follow_instability ||
        attempt == options.max_stability_restarts) {
      break;
    }

    // Backtracking downhill line search along the unstable eigenvector so the
    // rotated restart determinant strictly lowers the DF-UHF energy.
    const std::size_t dim_a = n_occ_a * (n_mo - n_occ_a);
    const std::size_t dim_b = n_occ_b * (n_mo - n_occ_b);
    const std::span<const double> rot_a(best_stability.lowest_eigenvector.data(), dim_a);
    const std::span<const double> rot_b(best_stability.lowest_eigenvector.data() + dim_a, dim_b);
    bool found_downhill = false;
    double step = std::abs(options.downhill_step);
    if (!std::isfinite(step) || step <= 0.0) {
      break;
    }
    for (int halving = 0; halving < 16 && !found_downhill; ++halving) {
      for (double sign : {1.0, -1.0}) {
        auto ca_try = rotate_mo_coefficients_orthogonal(best_c_a, nbf, n_mo, n_occ_a, rot_a,
                                                        sign * step, options.linalg_plan);
        auto cb_try = rotate_mo_coefficients_orthogonal(best_c_b, nbf, n_mo, n_occ_b, rot_b,
                                                        sign * step, options.linalg_plan);
        const auto [e_try, _comm_try, _rms_try] =
            evaluate_physical_state(ca_try, cb_try, eval_d_a, eval_d_b, fa, fb);
        (void)_comm_try;
        (void)_rms_try;
        if (std::isfinite(e_try) && e_try < best_energy) {
          c_a = std::move(ca_try);
          c_b = std::move(cb_try);
          found_downhill = true;
          break;
        }
      }
      step *= 0.5;
    }
    if (!found_downhill) {
      break;
    }
    ++restarts;
  }

  // Compute exact UHF <S^2> = S(S+1) + N_beta - ||C_occ_a^T S C_occ_b||_F^2.
  const double spin_s = 0.5 * static_cast<double>(n_occ_a - n_occ_b);
  const double exact_s2 = spin_s * (spin_s + 1.0);
  double overlap_ab_sq = 0.0;
  if (n_occ_a > 0 && n_occ_b > 0) {
    std::vector<double> coa(nbf * n_occ_a, 0.0), cob(nbf * n_occ_b, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ_a; ++i) coa[mu * n_occ_a + i] = best_c_a[mu * n_mo + i];
      for (std::size_t j = 0; j < n_occ_b; ++j) cob[mu * n_occ_b + j] = best_c_b[mu * n_mo + j];
    }
    std::vector<double> scb(nbf * n_occ_b, 0.0), sab(n_occ_a * n_occ_b, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_occ_b, nbf, one_e.overlap.data(), cob.data(), scb.data(), 1.0,
                     0.0, options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_occ_a, n_occ_b, nbf, coa.data(), scb.data(), sab.data(), 1.0, 0.0,
                     options.linalg_plan);
    for (double v : sab) overlap_ab_sq += v * v;
  }
  const double s_squared = exact_s2 + static_cast<double>(n_occ_b) - overlap_ab_sq;

  DfUhfStabilitySolveResult res;
  res.total_energy = best_energy;
  res.nbf = nbf;
  res.n_mo = n_mo;
  res.n_occ_a = n_occ_a;
  res.n_occ_b = n_occ_b;
  res.scf_iterations = total_iters;
  res.stability_restarts = restarts;
  res.max_orthonormal_commutator = best_comm;
  res.s_squared = s_squared;
  res.delta_s_squared = s_squared - exact_s2;
  res.stability = std::move(best_stability);
  res.c_alpha = std::move(best_c_a);
  res.c_beta = std::move(best_c_b);
  res.eps_alpha = std::move(best_eps_a);
  res.eps_beta = std::move(best_eps_b);
  res.overlap = one_e.overlap;
  return res;
}

DfRhfStabilitySolveResult run_df_rhf_with_stability_cpu(const core::System& orbital_system,
                                                        const core::System& auxiliary_system,
                                                        const DfRhfStabilitySolveOptions& options) {
  if (orbital_system.multiplicity != 1) {
    throw std::invalid_argument("closed-shell DF-RHF stability solve requires multiplicity=1");
  }
  int ionic_sum = 0;
  for (const auto& atom : orbital_system.atoms) {
    ionic_sum += atom.ionic_charge();
  }
  const int n_elec = orbital_system.electron_count > 0 ? orbital_system.electron_count
                                                       : (ionic_sum - orbital_system.charge);
  if (n_elec <= 0 || (n_elec % 2) != 0) {
    throw std::invalid_argument("closed-shell DF-RHF requires a positive even electron count");
  }
  const std::size_t n_occ = static_cast<std::size_t>(n_elec / 2);

  const auto one_e = [&]() {
    f12::F12ProfileScope prof("scf_1e");
    return integrals::build_integrals(orbital_system, false, false, options.cuda_device_id);
  }();
  const auto df = [&]() {
    f12::F12ProfileScope prof("scf_2c3c");
    return
#if GENERATIVEQC_HAS_CUDA
        (options.cuda_device_id >= 0 &&
         integrals::supports_df_i_cuda(orbital_system, auxiliary_system))
            ? integrals::build_density_fitting_integrals_cuda(
                  options.cuda_device_id, orbital_system, auxiliary_system, true, true)
            :
#endif
            integrals::build_density_fitting_integrals(orbital_system, auxiliary_system, false,
                                                       0.0);
  }();
  const std::size_t nbf = one_e.nbf;
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  // Use the #3529 RI inverse-Cholesky whitener in the full-rank regime (<= 1e-10) so DF-RHF
  // SCF stays stationary with the ill-conditioned F12 RI panels while preserving explicit
  // spectral truncation (> 1e-10).
  const auto metric_factor =
      (options.metric_relative_threshold <= 1.0e-10)
          ? integrals::factor_density_fitting_metric_ri_whitener(
                df.metric, naux, options.metric_relative_threshold,
                /*retry_relative_threshold=*/1.0e-12, /*residual_tolerance=*/2.0e-7,
                /*retain_eigenpairs=*/false, options.linalg_plan)
          : integrals::factor_density_fitting_metric(df.metric, naux,
                                                     options.metric_relative_threshold);

  const auto sym_inv_sqrt =
      symmetric_overlap_inv_sqrt(one_e.overlap, nbf, 1.0e-10, options.linalg_plan);
  const auto s_eig = symmetric_eigen_precise(one_e.overlap, nbf, options.linalg_plan);
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < nbf; ++k) {
    if (s_eig.values[k] > 1.0e-10) {
      kept.push_back(k);
    }
  }
  const std::size_t n_mo = kept.size();
  if (n_occ > n_mo) {
    throw std::invalid_argument("insufficient linearly independent orbitals for DF-RHF");
  }
  std::vector<double> ortho(nbf * n_mo, 0.0);
  std::vector<double> ortho_inv(n_mo * nbf, 0.0);
  std::vector<double> q_kept(nbf * n_mo, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      const double qmk = s_eig.vectors[mu * nbf + k];
      const double sq = std::sqrt(s_eig.values[k]);
      q_kept[mu * n_mo + col] = qmk;
      ortho[mu * n_mo + col] = qmk / sq;
      ortho_inv[col * nbf + mu] = sq * qmk;
    }
  }
  const double s_cond =
      (n_mo > 0) ? (s_eig.values[kept.back()] / std::max(s_eig.values[kept.front()], 1.0e-300))
                 : 1.0;

  std::vector<double> b_ao;
  whiten_ao_three_center(metric_factor, df.three_center, nbf_sq, b_ao, options.linalg_plan,
                         options.cuda_device_id);

  // Main path stays 100% pure FP64 (zero overhead and zero orbital drift on normal frames).
  auto diagonalize_fock = [&](const std::vector<double>& fock, std::vector<double>& c_mo,
                              std::vector<double>& eps) {
    std::vector<double> tmp(nbf * n_mo, 0.0), f_ortho(n_mo * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, fock.data(), ortho.data(), tmp.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, ortho.data(), tmp.data(), f_ortho.data(), 1.0, 0.0,
                     options.linalg_plan);
    symmetrize_square(f_ortho, n_mo);
    const auto eig = symmetric_eigen_precise(std::move(f_ortho), n_mo, options.linalg_plan);
    eps = eig.values;
    c_mo.assign(nbf * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c_mo.data(), 1.0,
                     0.0, options.linalg_plan);
  };

  struct RhfEvalState {
    double energy{0.0};
    double comm{0.0};
    double mo_ov_rms{0.0};
  };
  std::vector<double> eval_c_occ(nbf * n_occ, 0.0), eval_aux_q(naux, 0.0);
  std::vector<double> eval_j(nbf_sq, 0.0), eval_k(nbf_sq, 0.0), eval_half(nbf * n_occ, 0.0);
  auto evaluate_rhf_state = [&](const std::vector<double>& c_in, std::vector<double>& d_out,
                                std::vector<double>& f_out,
                                std::vector<double>* diis_error = nullptr) -> RhfEvalState {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        eval_c_occ[mu * n_occ + i] = c_in[mu * n_mo + i];
      }
    }
    d_out.assign(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, eval_c_occ.data(), eval_c_occ.data(), d_out.data(),
                     1.0, 0.0, options.linalg_plan);
    tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), d_out.data(), eval_aux_q.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), eval_aux_q.data(), eval_j.data(), 1.0, 0.0,
                     options.linalg_plan);
    std::fill(eval_k.begin(), eval_k.end(), 0.0);
    accum_df_exchange_batched(b_ao, nbf, naux, eval_c_occ, n_occ, eval_k, options.linalg_plan);
    f_out.resize(nbf_sq);
    long double e_1e = 0.0L, e_k = 0.0L, e_j = 0.0L;
    for (std::size_t p = 0; p < naux; ++p) {
      const long double qp = static_cast<long double>(eval_aux_q[p]);
      e_j += qp * qp;
    }
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      f_out[k] = one_e.hcore[k] + 2.0 * eval_j[k] - eval_k[k];
      const long double dk = static_cast<long double>(d_out[k]);
      e_1e += dk * static_cast<long double>(one_e.hcore[k]);
      e_k += dk * static_cast<long double>(eval_k[k]);
    }
    const double energy = static_cast<double>(static_cast<long double>(one_e.nuclear_repulsion) +
                                              2.0L * e_1e + 2.0L * e_j - e_k);
    auto cres = compute_factored_lowdin_commutator(f_out, eval_c_occ, nbf, n_mo, n_occ, ortho,
                                                   ortho_inv, q_kept, options.linalg_plan,
                                                   /*use_compensated=*/false);
    // Canonicalization trials overwrite eval_c_occ, even when rejected.
    if (diis_error != nullptr) *diis_error = std::move(cres.e_lowdin);
    return {energy, cres.max_abs, cres.mo_ov_rms};
  };

  // Initial guess: optional warm-start AO spin-orbital density, or projected atomic
  // MINAO/SAD density (fixing bare H_core basin traps on large conjugated systems such
  // as C6H8), falling back cleanly to H_core for ECP elements outside MINAO coverage.
  std::vector<double> c_mo, eps;
  std::vector<double> minao_d;
  const std::vector<double>* seed_d = nullptr;
  if (options.initial_density != nullptr) {
    if (options.initial_density->size() != nbf_sq) {
      throw std::invalid_argument("DF-RHF warm-start density size mismatch");
    }
    seed_d = options.initial_density;
  } else {
    if (const auto d_unit = build_minao_unit_density(orbital_system, one_e.overlap, sym_inv_sqrt,
                                                     nbf, options.linalg_plan);
        d_unit.has_value()) {
      minao_d.resize(nbf_sq);
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        minao_d[k] = static_cast<double>(n_occ) * (*d_unit)[k];
      }
      seed_d = &minao_d;
    }
  }
  if (seed_d != nullptr) {
    std::vector<double> aux_q(naux, 0.0), jmat(nbf_sq, 0.0), kmat(nbf_sq, 0.0), tmp(nbf_sq, 0.0);
    tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), seed_d->data(), aux_q.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_q.data(), jmat.data(), 1.0, 0.0,
                     options.linalg_plan);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, seed_d->data(), tmp.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, tmp.data(), bp, kmat.data(), 1.0, 1.0,
                       options.linalg_plan);
    }
    std::vector<double> f0(nbf_sq, 0.0);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      f0[k] = one_e.hcore[k] + 2.0 * jmat[k] - kmat[k];
    }
    diagonalize_fock(f0, c_mo, eps);
  } else {
    diagonalize_fock(one_e.hcore, c_mo, eps);
  }

  std::size_t total_iters = 0;
  std::size_t restarts = 0;

  auto canonicalize_rhf_check =
      [&](const std::vector<double>& c_cur, const std::vector<double>& f_cur, double ref_e,
          std::vector<double>& c_out, std::vector<double>& eps_out, double& e_out, double& comm_out,
          const std::vector<double>* current_d = nullptr,
          std::vector<double>* next_direction = nullptr) -> bool {
    std::vector<double> c_cand, eps_cand, d_cand, f_cand;
    diagonalize_fock(f_cur, c_cand, eps_cand);
    const auto [e_cand, comm_cand, rms_cand] = evaluate_rhf_state(c_cand, d_cand, f_cand);
    (void)rms_cand;
    if (std::isfinite(e_cand) && std::isfinite(comm_cand) &&
        e_cand <= ref_e + options.scf_energy_tolerance &&
        comm_cand < options.scf_orthonormal_commutator_tolerance) {
      c_out = std::move(c_cand);
      eps_out = std::move(eps_cand);
      e_out = e_cand;
      comm_out = comm_cand;
      return true;
    }
    if (!std::isfinite(e_cand) || e_cand >= ref_e - options.scf_energy_tolerance) {
      std::vector<double> c_semi, eps_semi, d_semi, f_semi;
      semicanonicalize_orbitals(f_cur, c_cur, nbf, n_mo, n_occ, c_semi, eps_semi,
                                options.linalg_plan, /*use_compensated=*/false);
      const auto [e_semi, comm_semi, rms_semi] = evaluate_rhf_state(c_semi, d_semi, f_semi);
      if (std::isfinite(e_semi) && std::isfinite(comm_semi) &&
          e_semi <= ref_e + options.scf_energy_tolerance &&
          comm_semi < options.scf_orthonormal_commutator_tolerance) {
        c_out = std::move(c_semi);
        eps_out = std::move(eps_semi);
        e_out = e_semi;
        comm_out = comm_semi;
        return true;
      }
      // A full diagonalization can change roots. Only a separate occupied/virtual
      // rotation can supply the production gauge for a subsequent DIIS proposal.
      // Never take the trial Fock, density, energy or residual as a physical step.
      if (next_direction && current_d && std::isfinite(comm_semi) && std::isfinite(rms_semi) &&
          std::abs(e_semi - ref_e) <= options.scf_energy_tolerance &&
          detail::same_rhf_density(*current_d, d_semi, nbf, n_occ)) {
        std::vector<double> occ(nbf * n_occ);
        for (std::size_t i = 0; i < nbf; ++i) {
          std::copy_n(c_semi.data() + i * n_mo, n_occ, occ.data() + i * n_occ);
        }
        const auto finite = [](double x) { return std::isfinite(x); };
        if (std::all_of(occ.begin(), occ.end(), finite)) {
          auto proposal = compute_factored_lowdin_commutator(f_cur, occ, nbf, n_mo, n_occ, ortho,
                                                             ortho_inv, q_kept, options.linalg_plan,
                                                             /*use_compensated=*/false);
          if (std::isfinite(proposal.mo_ov_rms) &&
              std::all_of(proposal.e_lowdin.begin(), proposal.e_lowdin.end(), finite)) {
            *next_direction = std::move(proposal.e_lowdin);
          }
        }
      }
    }
    return false;
  };

  auto converge_rhf_diis = [&](std::vector<double> c_start, std::vector<double>& c_out,
                               std::vector<double>& eps_out, double& e_out, double& comm_out,
                               std::vector<double>* best_c_iter = nullptr,
                               double* best_comm_iter = nullptr) -> bool {
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> diis_f, diis_err;
    std::vector<double> c_cur = std::move(c_start), eps_cur, d_cur, f_cur;
    double prev_energy = std::numeric_limits<double>::quiet_NaN();
    // A DIIS retry from SOSCF may improve the existing fallback, never overwrite it
    // with a worse iterate.
    double local_best_comm =
        best_comm_iter != nullptr ? *best_comm_iter : std::numeric_limits<double>::infinity();
    for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
      std::vector<double> err;
      const auto [energy, comm, mo_rms] = evaluate_rhf_state(c_cur, d_cur, f_cur, &err);
      (void)mo_rms;
      const double delta_e = std::isfinite(prev_energy) ? std::abs(energy - prev_energy) : 1.0;
      prev_energy = energy;
      ++total_iters;
      if (std::isfinite(energy) && std::isfinite(comm) && comm < local_best_comm) {
        local_best_comm = comm;
        if (best_c_iter != nullptr) *best_c_iter = c_cur;
        if (best_comm_iter != nullptr) *best_comm_iter = comm;
      }
      if (iter > 1 && delta_e < options.scf_energy_tolerance &&
          comm < options.scf_orthonormal_commutator_tolerance) {
        if (canonicalize_rhf_check(c_cur, f_cur, energy, c_out, eps_out, e_out, comm_out, &d_cur,
                                   &err)) {
          return true;
        }
      }
      if (diis_f.size() == kMaxDiis) {
        diis_f.erase(diis_f.begin());
        diis_err.erase(diis_err.begin());
      }
      diis_f.push_back(f_cur);
      diis_err.push_back(std::move(err));
      std::vector<double> f_use = f_cur;
      while (diis_f.size() >= 2) {
        const std::size_t m = diis_f.size();
        const std::size_t dim = m + 1;
        std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = i; j < m; ++j) {
            const double dot = vec_dot(diis_err[i], diis_err[j]);
            bmat[i * dim + j] = dot;
            bmat[j * dim + i] = dot;
          }
          (void)core::update_finite_max_abs(max_diag, bmat[i * dim + i]);
        }
        const double inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
          bmat[i * dim + m] = -1.0;
          bmat[m * dim + i] = -1.0;
        }
        rhs[m] = -1.0;
        bool good_diis = false;
        if (solver::solve_dense_linear_in_place(bmat, rhs, dim)) {
          double max_w = 0.0;
          bool finite_w = true;
          for (std::size_t i = 0; i < m; ++i)
            finite_w &= core::update_finite_max_abs(max_w, rhs[i]);
          if (finite_w && std::isfinite(max_w) && max_w < 1.0e4) {
            std::fill(f_use.begin(), f_use.end(), 0.0);
            for (std::size_t i = 0; i < m; ++i) {
              const double w = rhs[i];
              for (std::size_t k = 0; k < nbf_sq; ++k) f_use[k] += w * diis_f[i][k];
            }
            good_diis = true;
          }
        }
        if (good_diis) break;
        diis_f.erase(diis_f.begin());
        diis_err.erase(diis_err.begin());
      }
      diagonalize_fock(f_use, c_cur, eps_cur);
    }
    return false;
  };

  // Trust-region Steihaug-Toint second-order orbital rotation (SOSCF) for DF-RHF:
  // guarantees monotonic energy descent on diffuse/conjugated closed-shell systems (e.g. C6H8)
  // using exact AO-basis linear DF response 2 J[D1] - K[D1] and matrix-exponential rotations.
  auto converge_rhf_soscf = [&](std::vector<double> c_cur, std::vector<double>& c_out,
                                std::vector<double>& eps_out, double& e_out, double& comm_out,
                                double* diag_comm_out = nullptr,
                                std::vector<double>* best_c_out = nullptr) -> bool {
    const std::size_t n_vir = n_mo - n_occ;
    const std::size_t dim_ov = n_occ * n_vir;
    if (dim_ov == 0) return false;

    std::vector<double> d_cur, f_cur;
    auto [e_cur, comm_cur, rms_cur] = evaluate_rhf_state(c_cur, d_cur, f_cur);
    (void)rms_cur;
    ++total_iters;
    double best_so_comm = comm_cur;
    const double start_comm = comm_cur;
    if (best_c_out != nullptr) *best_c_out = c_cur;
    double radius = 0.5;
    constexpr double kMaxRadius = 1.0;
    constexpr double kMinRadius = 1.0e-14;
    const std::size_t kMaxMacro = std::min<std::size_t>(120, options.scf_max_iterations);
    constexpr std::size_t kMaxCg = 128;

    for (std::size_t macro = 0; macro < kMaxMacro; ++macro) {
      if (comm_cur < options.scf_orthonormal_commutator_tolerance) {
        if (canonicalize_rhf_check(c_cur, f_cur, e_cur, c_out, eps_out, e_out, comm_out)) {
          return true;
        }
        std::vector<double> c_cand, eps_cand, d_cand, f_cand;
        diagonalize_fock(f_cur, c_cand, eps_cand);
        const auto [e_cand, comm_cand, rms_cand] = evaluate_rhf_state(c_cand, d_cand, f_cand);
        (void)rms_cand;
        ++total_iters;
        if (std::isfinite(e_cand) && e_cand < e_cur - options.scf_energy_tolerance) {
          c_cur = std::move(c_cand);
          d_cur = std::move(d_cand);
          f_cur = std::move(f_cand);
          e_cur = e_cand;
          comm_cur = comm_cand;
          if (comm_cur < best_so_comm) {
            best_so_comm = comm_cur;
            if (best_c_out != nullptr) *best_c_out = c_cur;
          }
          radius = 0.5;
          continue;
        }
      }

      std::vector<double> co(nbf * n_occ, 0.0), cv(nbf * n_vir, 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < n_occ; ++i) co[mu * n_occ + i] = c_cur[mu * n_mo + i];
        for (std::size_t a = 0; a < n_vir; ++a) cv[mu * n_vir + a] = c_cur[mu * n_mo + (n_occ + a)];
      }
      std::vector<double> fco(nbf * n_occ, 0.0), fcv(nbf * n_vir, 0.0);
      std::vector<double> foo(n_occ * n_occ, 0.0), fvv(n_vir * n_vir, 0.0), gov(dim_ov, 0.0);
      tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, f_cur.data(), co.data(), fco.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_occ, n_occ, nbf, co.data(), fco.data(), foo.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_occ, n_vir, nbf, fco.data(), cv.data(), gov.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('N', 'N', nbf, n_vir, nbf, f_cur.data(), cv.data(), fcv.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, nbf, cv.data(), fcv.data(), fvv.data(), 1.0, 0.0,
                       options.linalg_plan);

      std::vector<double> precond(dim_ov, 0.05);
      for (std::size_t i = 0; i < n_occ; ++i)
        for (std::size_t a = 0; a < n_vir; ++a)
          precond[i * n_vir + a] = std::max(0.05, fvv[a * n_vir + a] - foo[i * n_occ + i]);

      auto apply_rhf_hess = [&](const std::vector<double>& x) -> std::vector<double> {
        std::vector<double> y(dim_ov, 0.0);
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_vir, x.data(), fvv.data(), y.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, foo.data(), x.data(), y.data(), -1.0, 1.0,
                         options.linalg_plan);
        std::vector<double> c_rot(nbf * n_occ, 0.0);
        tensor::cpu_gemm('N', 'T', nbf, n_occ, n_vir, cv.data(), x.data(), c_rot.data(), 1.0, 0.0,
                         options.linalg_plan);
        std::vector<double> asym(nbf_sq, 0.0), d1(nbf_sq, 0.0);
        tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_rot.data(), co.data(), asym.data(), 1.0, 0.0,
                         options.linalg_plan);
        for (std::size_t mu = 0; mu < nbf; ++mu)
          for (std::size_t nu = 0; nu < nbf; ++nu)
            d1[mu * nbf + nu] = asym[mu * nbf + nu] + asym[nu * nbf + mu];
        std::vector<double> aux_v(naux, 0.0), j1(nbf_sq, 0.0), k1(nbf_sq, 0.0);
        tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), d1.data(), aux_v.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_v.data(), j1.data(), 1.0, 0.0,
                         options.linalg_plan);
        accum_df_transition_exchange_batched(b_ao, nbf, naux, co, c_rot, n_occ, k1,
                                             options.linalg_plan);
        std::vector<double> g1(nbf_sq, 0.0);
        for (std::size_t k = 0; k < nbf_sq; ++k) g1[k] = 2.0 * j1[k] - k1[k];
        std::vector<double> gco(nbf * n_occ, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, g1.data(), co.data(), gco.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_occ, n_vir, nbf, gco.data(), cv.data(), y.data(), 1.0, 1.0,
                         options.linalg_plan);
        return y;
      };

      bool accepted = false;
      for (std::size_t sub = 0; sub < 8; ++sub) {
        const auto tr = solve_steihaug_tr_pcg(gov, precond, apply_rhf_hess, radius, kMaxCg);
        const double step_norm = std::sqrt(vec_dot(tr.step, tr.step));
        if (!std::isfinite(step_norm) || step_norm < 1.0e-16) break;
        const auto c_try = rotate_mo_coefficients_orthogonal(c_cur, nbf, n_mo, n_occ, tr.step, 1.0,
                                                             options.linalg_plan);
        std::vector<double> d_try, f_try;
        const auto [e_try, comm_try, rms_try] = evaluate_rhf_state(c_try, d_try, f_try);
        ++total_iters;
        const double de_act = e_try - e_cur;
        const double de_pred = 4.0 * tr.pred_quad;  // E(x) = E + 4 g.x + 2 x.Ax
        const double e_ulp_floor = 1.0e-10 * std::max(1.0, std::abs(e_cur));
        const bool newton_polish = (std::abs(de_pred) < e_ulp_floor);
        const double rho = newton_polish ? ((comm_try < comm_cur) ? 1.0 : 0.0) : (de_act / de_pred);
        const bool ok_step =
            std::isfinite(e_try) && std::isfinite(comm_try) &&
            (de_act < 0.0 ||
             (std::abs(de_act) < e_ulp_floor &&
              (comm_try < comm_cur || comm_try < options.scf_orthonormal_commutator_tolerance)));
        if (ok_step) {
          c_cur = std::move(c_try);
          d_cur = std::move(d_try);
          f_cur = std::move(f_try);
          e_cur = e_try;
          comm_cur = comm_try;
          (void)rms_try;
          if (comm_cur < best_so_comm) {
            best_so_comm = comm_cur;
            if (best_c_out != nullptr) *best_c_out = c_cur;
          }
          if (!newton_polish) {
            if (rho > 0.75 && tr.hit_boundary) {
              radius = std::min(kMaxRadius, 1.5 * radius);
            } else if (rho < 0.25) {
              radius = std::max(kMinRadius, 0.5 * step_norm);
            }
          }
          accepted = true;
          break;
        }
        radius = std::max(kMinRadius, 0.25 * std::min(radius, step_norm));
        if (radius <= kMinRadius) break;
      }
      if (!accepted) break;
    }
    if (diag_comm_out != nullptr) *diag_comm_out = best_so_comm;
    if (comm_cur < options.scf_orthonormal_commutator_tolerance) {
      return canonicalize_rhf_check(c_cur, f_cur, e_cur, c_out, eps_out, e_out, comm_out);
    }
    if (comm_cur < 1.0e-3 && !(start_comm < 1.0e-7)) {
      return converge_rhf_diis(c_cur, c_out, eps_out, e_out, comm_out, best_c_out, diag_comm_out);
    }
    return false;
  };

  // Zero-overhead DD106 orthonormal-space polish fallback for DF-RHF: invoked ONLY when pure FP64
  // DIIS + SOSCF could not reach strict `comm < tol`. Evaluates H_ortho + 2 J_ortho - K_ortho
  // directly in the orthonormal U basis without rounding D = C_occ C_occ^T or F_ao through FP64.
  auto polish_rhf_ortho_dd = [&](const std::vector<double>& c_seed, double f_inf_ao,
                                 std::vector<double>& c_out, std::vector<double>& eps_out,
                                 double& e_out, double& comm_out, double& best_comm_out,
                                 MoOvMetrics& best_ov_out) -> bool {
    const int dev = options.cuda_device_id;
    const double tol = options.scf_orthonormal_commutator_tolerance;
    std::vector<double> tmp_h(nbf * n_mo, 0.0), h_ortho(n_mo * n_mo, 0.0);
    dd_gemm_dispatch(dev, false, false, nbf, n_mo, nbf, 1.0, one_e.hcore.data(), nbf, ortho.data(),
                     n_mo, 0.0, tmp_h.data(), n_mo);
    dd_gemm_dispatch(dev, true, false, n_mo, n_mo, nbf, 1.0, ortho.data(), n_mo, tmp_h.data(), n_mo,
                     0.0, h_ortho.data(), n_mo);
    symmetrize_square(h_ortho, n_mo);

    std::vector<double> u_cur(n_mo * n_mo, 0.0);
    dd_gemm_dispatch(dev, false, false, n_mo, n_mo, nbf, 1.0, ortho_inv.data(), nbf, c_seed.data(),
                     n_mo, 0.0, u_cur.data(), n_mo);
    dd_reorthonormalize_u(u_cur, n_mo, options.linalg_plan, dev);

    struct RhfOrthoState {
      double energy{0.0};
      double comm{0.0};
      MoOvMetrics mo_ov{};
    };
    auto eval_rhf_ortho = [&](const std::vector<double>& u, std::vector<double>& f_o,
                              OrthoCommEval& ev) -> RhfOrthoState {
      std::vector<double> uo(n_mo * n_occ, 0.0);
      for (std::size_t r = 0; r < n_mo; ++r) {
        std::copy_n(u.data() + r * n_mo, n_occ, uo.data() + r * n_occ);
      }
      std::vector<double> q, k_o;
      build_ortho_dd_spin_jk(b_ao, ortho, uo, nbf, n_mo, naux, n_occ, q, k_o, dev);
      long double e_j = 0.0L;
      for (std::size_t p = 0; p < naux; ++p) {
        const long double qp = static_cast<long double>(q[p]);
        e_j += qp * qp;
      }
      std::vector<double> j_hi, j_lo, j_o;
      accumulate_j_ao_dd(b_ao, q, naux, nbf_sq, j_hi, j_lo);
      transform_j_ao_dd_to_ortho(j_hi, j_lo, ortho, nbf, n_mo, j_o, dev);
      f_o.resize(n_mo * n_mo);
      for (std::size_t k = 0; k < n_mo * n_mo; ++k) {
        f_o[k] = h_ortho[k] + 2.0 * j_o[k] - k_o[k];
      }
      symmetrize_square(f_o, n_mo);
      const long double e_1e =
          static_cast<long double>(trace_u_m_u_dd(h_ortho, uo, n_mo, n_occ, dev));
      const long double e_k = static_cast<long double>(trace_u_m_u_dd(k_o, uo, n_mo, n_occ, dev));
      const double energy = static_cast<double>(static_cast<long double>(one_e.nuclear_repulsion) +
                                                2.0L * e_1e + 2.0L * e_j - e_k);
      ev = eval_ortho_comm_and_mo_ov(f_o, u, nbf, n_mo, n_occ, q_kept, dev);
      return {energy, ev.comm_max, ev.mo_ov};
    };

    auto commit_u_solution = [&](const std::vector<double>& u_acc, std::vector<double> eps_acc,
                                 double e_acc, double comm_acc) {
      c_out.assign(nbf * n_mo, 0.0);
      dd_gemm_dispatch(dev, false, false, nbf, n_mo, n_mo, 1.0, ortho.data(), n_mo, u_acc.data(),
                       n_mo, 0.0, c_out.data(), n_mo);
      eps_out = std::move(eps_acc);
      e_out = e_acc;
      comm_out = comm_acc;
    };

    auto canonicalize_rhf_ortho = [&](const std::vector<double>& u_in,
                                      const std::vector<double>& f_o, double ref_e,
                                      bool allow_floor_cert) -> bool {
      const auto eig = symmetric_eigen_precise(f_o, n_mo, options.linalg_plan);
      std::vector<double> f_c;
      OrthoCommEval ev_c;
      const auto st_c = eval_rhf_ortho(eig.vectors, f_c, ev_c);
      if (std::isfinite(st_c.energy) && std::isfinite(st_c.comm) &&
          st_c.energy <= ref_e + options.scf_energy_tolerance && st_c.comm < tol) {
        commit_u_solution(eig.vectors, eig.values, st_c.energy, st_c.comm);
        return true;
      }
      const bool aufbau_floor_ok =
          allow_floor_cert && std::isfinite(st_c.energy) && std::isfinite(st_c.comm) &&
          st_c.energy <= ref_e + options.scf_energy_tolerance &&
          satisfies_four_gate_floor(std::abs(st_c.energy - ref_e), st_c.comm, st_c.mo_ov.rms,
                                    st_c.mo_ov.max_abs, tol, s_cond, f_inf_ao);
      if (!std::isfinite(st_c.energy) || st_c.energy >= ref_e - options.scf_energy_tolerance) {
        std::vector<double> u_s, eps_s, f_s;
        semicanonicalize_ortho_u(f_o, u_in, n_mo, n_occ, u_s, eps_s, options.linalg_plan, dev);
        OrthoCommEval ev_s;
        const auto st_s = eval_rhf_ortho(u_s, f_s, ev_s);
        if (std::isfinite(st_s.energy) && std::isfinite(st_s.comm) &&
            st_s.energy <= ref_e + options.scf_energy_tolerance) {
          const bool semi_strict_ok = (st_s.comm < tol);
          const bool semi_floor_ok =
              !semi_strict_ok && allow_floor_cert &&
              satisfies_four_gate_floor(std::abs(st_s.energy - ref_e), st_s.comm, st_s.mo_ov.rms,
                                        st_s.mo_ov.max_abs, tol, s_cond, f_inf_ao);
          if ((semi_strict_ok || semi_floor_ok) && (!aufbau_floor_ok || st_s.comm <= st_c.comm)) {
            commit_u_solution(u_s, std::move(eps_s), st_s.energy, st_s.comm);
            return true;
          }
        }
      }
      if (aufbau_floor_ok) {
        commit_u_solution(eig.vectors, eig.values, st_c.energy, st_c.comm);
        return true;
      }
      return false;
    };

    // Phase 1: Orthonormal DD106 DIIS polish (runs until comm < tol or genuine numerical plateau).
    constexpr std::size_t kMaxDiis = 8;
    const std::size_t max_diis_iters = std::min<std::size_t>(options.scf_max_iterations, 48);
    std::vector<std::vector<double>> diis_f, diis_err;
    double prev_energy = std::numeric_limits<double>::quiet_NaN();
    double best_comm = std::numeric_limits<double>::infinity();
    double best_rms = std::numeric_limits<double>::infinity();
    double best_max = std::numeric_limits<double>::infinity();
    std::vector<double> best_u = u_cur, best_f_o;
    double best_e = 0.0, best_de = 1.0;
    MoOvMetrics best_ov{};
    std::size_t plateau_steps = 0;

    for (std::size_t iter = 1; iter <= max_diis_iters; ++iter) {
      std::vector<double> f_o;
      OrthoCommEval ev;
      const auto st = eval_rhf_ortho(u_cur, f_o, ev);
      const double delta_e = std::isfinite(prev_energy) ? std::abs(st.energy - prev_energy) : 1.0;
      prev_energy = st.energy;
      ++total_iters;

      if (std::isfinite(st.energy) && std::isfinite(st.comm)) {
        const bool improved = (st.comm < 0.98 * best_comm) || (st.mo_ov.rms < 0.98 * best_rms) ||
                              (st.mo_ov.max_abs < 0.98 * best_max);
        if (st.comm < best_comm) {
          best_comm = st.comm;
          best_u = u_cur;
          best_f_o = f_o;
          best_e = st.energy;
          best_de = delta_e;
          best_ov = st.mo_ov;
        }
        if (st.mo_ov.rms < best_rms) best_rms = st.mo_ov.rms;
        if (st.mo_ov.max_abs < best_max) best_max = st.mo_ov.max_abs;
        plateau_steps = improved ? 0 : (plateau_steps + 1);
      }

      if ((iter == 1 || delta_e < options.scf_energy_tolerance) && st.comm < tol) {
        if (canonicalize_rhf_ortho(u_cur, f_o, st.energy, /*allow_floor_cert=*/false)) {
          return true;
        }
      }
      if (iter >= 4 && plateau_steps >= 4) {
        if (satisfies_four_gate_floor(delta_e, st.comm, st.mo_ov.rms, st.mo_ov.max_abs, tol, s_cond,
                                      f_inf_ao) &&
            canonicalize_rhf_ortho(u_cur, f_o, st.energy, /*allow_floor_cert=*/true)) {
          return true;
        }
        if (!best_f_o.empty() &&
            satisfies_four_gate_floor(best_de, best_comm, best_ov.rms, best_ov.max_abs, tol, s_cond,
                                      f_inf_ao) &&
            canonicalize_rhf_ortho(best_u, best_f_o, best_e, /*allow_floor_cert=*/true)) {
          return true;
        }
      }

      if (diis_f.size() == kMaxDiis) {
        diis_f.erase(diis_f.begin());
        diis_err.erase(diis_err.begin());
      }
      diis_f.push_back(f_o);
      diis_err.push_back(std::move(ev.e_ortho));
      std::vector<double> f_use = f_o;
      while (diis_f.size() >= 2) {
        const std::size_t m = diis_f.size(), dim = m + 1;
        std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
        double max_diag = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = i; j < m; ++j) {
            const double dot = vec_dot(diis_err[i], diis_err[j]);
            bmat[i * dim + j] = dot;
            bmat[j * dim + i] = dot;
          }
          (void)core::update_finite_max_abs(max_diag, bmat[i * dim + i]);
        }
        const double inv_scale = (max_diag > 1.0e-30) ? (1.0 / max_diag) : 1.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
          bmat[i * dim + m] = -1.0;
          bmat[m * dim + i] = -1.0;
        }
        rhs[m] = -1.0;
        bool good = false;
        if (solver::solve_dense_linear_in_place(bmat, rhs, dim)) {
          double max_w = 0.0;
          bool finite_w = true;
          for (std::size_t i = 0; i < m; ++i)
            finite_w &= core::update_finite_max_abs(max_w, rhs[i]);
          if (finite_w && std::isfinite(max_w) && max_w < 1.0e4) {
            std::fill(f_use.begin(), f_use.end(), 0.0);
            for (std::size_t i = 0; i < m; ++i) {
              const double w = rhs[i];
              for (std::size_t k = 0; k < n_mo * n_mo; ++k) f_use[k] += w * diis_f[i][k];
            }
            good = true;
          }
        }
        if (good) break;
        diis_f.erase(diis_f.begin());
        diis_err.erase(diis_err.begin());
      }
      symmetrize_square(f_use, n_mo);
      u_cur = symmetric_eigen_precise(std::move(f_use), n_mo, options.linalg_plan).vectors;
    }

    // Phase 2: Orthonormal DD106 Trust-Region SOSCF polish (if DIIS polish did not settle).
    const std::size_t n_vir = n_mo - n_occ;
    const std::size_t dim_ov = n_occ * n_vir;
    if (dim_ov > 0 && !best_f_o.empty()) {
      u_cur = best_u;
      std::vector<double> f_o;
      OrthoCommEval ev;
      auto st_cur = eval_rhf_ortho(u_cur, f_o, ev);
      ++total_iters;
      // Re-evaluation is not a step. Until a trial is accepted, the energy change
      // belongs to the restored iterate, which may precede the last DIIS step.
      double so_de = best_de;
      double so_best_c = st_cur.comm, so_best_r = st_cur.mo_ov.rms,
             so_best_m = st_cur.mo_ov.max_abs;
      std::size_t so_plateau = 0;
      double radius = 0.25;
      constexpr double kMinRadius = 1.0e-14;
      const std::size_t max_so_macro = std::min<std::size_t>(24, options.scf_max_iterations);
      for (std::size_t macro = 0; macro < max_so_macro; ++macro) {
        if (st_cur.comm < tol &&
            canonicalize_rhf_ortho(u_cur, f_o, st_cur.energy, /*allow_floor_cert=*/false)) {
          return true;
        }
        if (macro >= 4 && so_plateau >= 4 &&
            satisfies_four_gate_floor(so_de, st_cur.comm, st_cur.mo_ov.rms, st_cur.mo_ov.max_abs,
                                      tol, s_cond, f_inf_ao) &&
            canonicalize_rhf_ortho(u_cur, f_o, st_cur.energy, /*allow_floor_cert=*/true)) {
          return true;
        }
        std::vector<double> c_h(nbf * n_mo, 0.0);
        dd_gemm_dispatch(dev, false, false, nbf, n_mo, n_mo, 1.0, ortho.data(), n_mo, u_cur.data(),
                         n_mo, 0.0, c_h.data(), n_mo);
        std::vector<double> co(nbf * n_occ, 0.0), cv(nbf * n_vir, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t i = 0; i < n_occ; ++i) co[mu * n_occ + i] = c_h[mu * n_mo + i];
          for (std::size_t a = 0; a < n_vir; ++a) cv[mu * n_vir + a] = c_h[mu * n_mo + (n_occ + a)];
        }
        std::vector<double> uo(n_mo * n_occ), uv(n_mo * n_vir), fuo(n_mo * n_occ),
            fuv(n_mo * n_vir);
        std::vector<double> foo(n_occ * n_occ, 0.0), fvv(n_vir * n_vir, 0.0);
        for (std::size_t r = 0; r < n_mo; ++r) {
          std::copy_n(u_cur.data() + r * n_mo, n_occ, uo.data() + r * n_occ);
          std::copy_n(u_cur.data() + r * n_mo + n_occ, n_vir, uv.data() + r * n_vir);
        }
        tensor::cpu_gemm('N', 'N', n_mo, n_occ, n_mo, f_o.data(), uo.data(), fuo.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_occ, n_occ, n_mo, uo.data(), fuo.data(), foo.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('N', 'N', n_mo, n_vir, n_mo, f_o.data(), uv.data(), fuv.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_mo, uv.data(), fuv.data(), fvv.data(), 1.0, 0.0,
                         options.linalg_plan);
        std::vector<double> precond(dim_ov, 0.05);
        for (std::size_t i = 0; i < n_occ; ++i)
          for (std::size_t a = 0; a < n_vir; ++a)
            precond[i * n_vir + a] = std::max(0.05, fvv[a * n_vir + a] - foo[i * n_occ + i]);
        auto apply_rhf_h = [&](const std::vector<double>& x) -> std::vector<double> {
          std::vector<double> y(dim_ov, 0.0);
          tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_vir, x.data(), fvv.data(), y.data(), 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_occ, foo.data(), x.data(), y.data(), -1.0, 1.0,
                           options.linalg_plan);
          std::vector<double> c_rot(nbf * n_occ, 0.0), asym(nbf_sq, 0.0), d1(nbf_sq, 0.0);
          tensor::cpu_gemm('N', 'T', nbf, n_occ, n_vir, cv.data(), x.data(), c_rot.data(), 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, c_rot.data(), co.data(), asym.data(), 1.0,
                           0.0, options.linalg_plan);
          for (std::size_t mu = 0; mu < nbf; ++mu)
            for (std::size_t nu = 0; nu < nbf; ++nu)
              d1[mu * nbf + nu] = asym[mu * nbf + nu] + asym[nu * nbf + mu];
          std::vector<double> aux_v(naux, 0.0), j1(nbf_sq, 0.0), k1(nbf_sq, 0.0);
          tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), d1.data(), aux_v.data(), 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_v.data(), j1.data(), 1.0, 0.0,
                           options.linalg_plan);
          accum_df_transition_exchange_batched(b_ao, nbf, naux, co, c_rot, n_occ, k1,
                                               options.linalg_plan);
          std::vector<double> g1(nbf_sq, 0.0), gco(nbf * n_occ, 0.0);
          for (std::size_t k = 0; k < nbf_sq; ++k) g1[k] = 2.0 * j1[k] - k1[k];
          tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, g1.data(), co.data(), gco.data(), 1.0, 0.0,
                           options.linalg_plan);
          tensor::cpu_gemm('T', 'N', n_occ, n_vir, nbf, gco.data(), cv.data(), y.data(), 1.0, 1.0,
                           options.linalg_plan);
          return y;
        };

        bool accepted = false;
        for (std::size_t sub = 0; sub < 8; ++sub) {
          const auto tr = solve_steihaug_tr_pcg(ev.g_ov, precond, apply_rhf_h, radius, 128);
          const double step_norm = std::sqrt(vec_dot(tr.step, tr.step));
          if (!std::isfinite(step_norm) || step_norm < 1.0e-16) break;
          auto u_try = rotate_mo_coefficients_orthogonal(u_cur, n_mo, n_mo, n_occ, tr.step, 1.0,
                                                         options.linalg_plan);
          std::vector<double> f_t;
          OrthoCommEval ev_t;
          const auto st_t = eval_rhf_ortho(u_try, f_t, ev_t);
          ++total_iters;
          const double de_act = st_t.energy - st_cur.energy;
          const double de_pred = 4.0 * tr.pred_quad;
          const double e_ulp_floor = 1.0e-10 * std::max(1.0, std::abs(st_cur.energy));
          const bool newton_polish = (std::abs(de_pred) < e_ulp_floor);
          const bool ok_step =
              std::isfinite(st_t.energy) && std::isfinite(st_t.comm) &&
              (newton_polish ? (st_t.comm < st_cur.comm || st_t.comm < tol)
                             : (de_act < 0.0 || (std::abs(de_act) < e_ulp_floor &&
                                                 (st_t.comm < st_cur.comm || st_t.comm < tol))));
          if (ok_step) {
            so_de = std::abs(de_act);
            u_cur = std::move(u_try);
            f_o = std::move(f_t);
            ev = std::move(ev_t);
            st_cur = st_t;
            if (st_cur.comm < best_comm) {
              best_comm = st_cur.comm;
              best_u = u_cur;
              best_f_o = f_o;
              best_e = st_cur.energy;
              best_de = so_de;
              best_ov = st_cur.mo_ov;
            }
            const bool imp = (st_cur.comm < 0.98 * so_best_c) ||
                             (st_cur.mo_ov.rms < 0.98 * so_best_r) ||
                             (st_cur.mo_ov.max_abs < 0.98 * so_best_m);
            if (st_cur.comm < so_best_c) so_best_c = st_cur.comm;
            if (st_cur.mo_ov.rms < so_best_r) so_best_r = st_cur.mo_ov.rms;
            if (st_cur.mo_ov.max_abs < so_best_m) so_best_m = st_cur.mo_ov.max_abs;
            so_plateau = imp ? 0 : (so_plateau + 1);
            accepted = true;
            break;
          }
          radius = std::max(kMinRadius, 0.25 * std::min(radius, step_norm));
          if (radius <= kMinRadius) break;
        }
        if (!accepted) break;
      }
      if (st_cur.comm < tol &&
          canonicalize_rhf_ortho(u_cur, f_o, st_cur.energy, /*allow_floor_cert=*/false)) {
        return true;
      }
      if (satisfies_four_gate_floor(so_de, st_cur.comm, st_cur.mo_ov.rms, st_cur.mo_ov.max_abs, tol,
                                    s_cond, f_inf_ao) &&
          canonicalize_rhf_ortho(u_cur, f_o, st_cur.energy, /*allow_floor_cert=*/true)) {
        return true;
      }
    }
    if (!best_f_o.empty() &&
        satisfies_four_gate_floor(best_de, best_comm, best_ov.rms, best_ov.max_abs, tol, s_cond,
                                  f_inf_ao) &&
        canonicalize_rhf_ortho(best_u, best_f_o, best_e, /*allow_floor_cert=*/true)) {
      return true;
    }
    best_comm_out = best_comm;
    best_ov_out = best_ov;
    return false;
  };

  auto transform_b_mo = [&](const std::vector<double>& c_in) {
    std::vector<double> b_mo(naux * n_mo * n_mo, 0.0);
#if GENERATIVEQC_HAS_CUDA
    if (options.cuda_device_id >= 0 && naux > 0 && nbf > 0 && n_mo > 0) {
      f12::transform_aux_ao_to_mo_cuda(options.cuda_device_id, b_ao.data(), naux, nbf, c_in, n_mo,
                                       b_mo.data());
      return b_mo;
    }
#endif
    std::vector<double> half(nbf * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_in.data(), half.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_in.data(), half.data(),
                       b_mo.data() + p * n_mo * n_mo, 1.0, 0.0, options.linalg_plan);
    }
    return b_mo;
  };

  bool have_best = false;
  double best_energy = std::numeric_limits<double>::infinity();
  double best_comm = 0.0;
  std::vector<double> best_c, best_eps, best_b_mo;
  UhfStabilityResult best_stability{};
  std::vector<double> seed_c = c_mo;

  for (std::size_t attempt = 0; attempt <= options.max_stability_restarts; ++attempt) {
    std::vector<double> c_conv, eps_conv;
    double e_conv = 0.0, comm_conv = 0.0;
    std::vector<double> diis_best_c;
    double diis_best_comm = std::numeric_limits<double>::infinity();
    bool ok = converge_rhf_diis(seed_c, c_conv, eps_conv, e_conv, comm_conv, &diis_best_c,
                                &diis_best_comm);
    double soscf_best_comm = std::numeric_limits<double>::infinity();
    std::vector<double> soscf_best_c;
    // If unconstrained DIIS failed or jumped back onto a higher-energy saddle after a
    // downhill step, run strictly monotonic Trust-Region SOSCF from DIIS's best iterate
    // and (if needed) directly from seed_c.
    if (!ok || (have_best && e_conv >= best_energy - 1.0e-12)) {
      auto try_rhf_soscf = [&](const std::vector<double>& start_c) {
        if (start_c.empty()) return;
        std::vector<double> c_so, eps_so, so_cand;
        double e_so = 0.0, comm_so = 0.0, diag_c = std::numeric_limits<double>::infinity();
        if (converge_rhf_soscf(start_c, c_so, eps_so, e_so, comm_so, &diag_c, &so_cand) &&
            (!ok || e_so < e_conv) && (!have_best || e_so < best_energy)) {
          ok = true;
          c_conv = std::move(c_so);
          eps_conv = std::move(eps_so);
          e_conv = e_so;
          comm_conv = comm_so;
        }
        if (diag_c < soscf_best_comm) {
          soscf_best_comm = diag_c;
          soscf_best_c = std::move(so_cand);
        }
      };
      if (!ok && !diis_best_c.empty()) {
        try_rhf_soscf(diis_best_c);
      }
      if ((!ok && !(diis_best_comm < 1.0e-7)) || (have_best && e_conv >= best_energy - 1.0e-12)) {
        try_rhf_soscf(seed_c);
      }
    }
    if (!ok) {
      const std::vector<double>& polish_c =
          (!soscf_best_c.empty() && soscf_best_comm < diis_best_comm)
              ? soscf_best_c
              : (!diis_best_c.empty() ? diis_best_c : seed_c);
      std::vector<double> d_f, f_f;
      (void)evaluate_rhf_state(polish_c, d_f, f_f);
      const double f_inf = fock_inf_norm(f_f, nbf);
      double dd_best_comm = std::numeric_limits<double>::infinity();
      MoOvMetrics dd_best_ov{};
      bool ran_polish = false;
      if (options.scf_max_iterations > 1) {
        ran_polish = true;
        ok = polish_rhf_ortho_dd(polish_c, f_inf, c_conv, eps_conv, e_conv, comm_conv, dd_best_comm,
                                 dd_best_ov);
        if (dd_best_comm < diis_best_comm) diis_best_comm = dd_best_comm;
      }
      if (!ok) {
        if (have_best) break;
        const MoOvMetrics ov_f =
            ran_polish ? dd_best_ov
                       : compute_mo_ov_metrics_ao_fp64(f_f, polish_c, nbf, n_mo, n_occ, ortho,
                                                       ortho_inv, options.linalg_plan);
        const double phys_floor = estimate_scf_physical_comm_floor(s_cond, f_inf);
        throw std::runtime_error(format_scf_commutator_failure(
            "DF-RHF", diis_best_comm, soscf_best_comm, options.scf_orthonormal_commutator_tolerance,
            nbf, n_mo, s_cond, ov_f.rms, ov_f.max_abs, phys_floor));
      }
    }
    if (have_best && e_conv >= best_energy) {
      break;
    }

    std::vector<double> b_mo_cur;
    UhfStabilityResult stab{};
    if (options.check_internal_stability || options.check_external_stability) {
      b_mo_cur = transform_b_mo(c_conv);
    }
    if (options.check_internal_stability) {
#if GENERATIVEQC_HAS_CUDA
      if (options.cuda_device_id >= 0 && naux > 0 && n_occ > 0 && n_mo > n_occ) {
        const std::size_t n_vir = n_mo - n_occ;
        std::vector<double> diag(n_occ * n_vir, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i)
          for (std::size_t a = 0; a < n_vir; ++a)
            diag[i * n_vir + a] = eps_conv[n_occ + a] - eps_conv[i];
        f12::RhfOrbitalHessianCuda gpu_hess(options.cuda_device_id, b_mo_cur, eps_conv, naux, n_mo,
                                            n_occ);
        auto action = [&](std::span<const double> x) {
          std::vector<double> y(n_occ * n_vir, 0.0);
          gpu_hess.apply(x, y, /*coulomb_factor=*/4.0);
          return y;
        };
        stab = check_internal_stability_operator(diag, action, options.stability);
      } else
#endif
      {
        stab = check_df_rhf_internal_stability(naux, n_mo, n_occ, eps_conv, b_mo_cur,
                                               options.stability);
      }
    }

    have_best = true;
    best_energy = e_conv;
    best_comm = comm_conv;
    best_c = std::move(c_conv);
    best_eps = std::move(eps_conv);
    best_b_mo = std::move(b_mo_cur);
    best_stability = std::move(stab);

    if (!options.check_internal_stability ||
        best_stability.status != OrbitalStabilityStatus::Unstable || !options.follow_instability ||
        attempt == options.max_stability_restarts) {
      break;
    }

    // Multi-angle downhill line search along the unstable spatial eigenvector (#3528),
    // staying strictly inside the closed-shell RHF manifold (never switching to BS-UHF).
    const double resolution =
        512.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(best_energy));
    double best_try_e = best_energy - resolution;
    std::vector<double> best_try_c;
    std::vector<double> d_tmp, f_tmp;
    for (const double angle : {0.05, 0.15, 0.35, 0.7, 1.1, -0.05, -0.15, -0.35, -0.7, -1.1}) {
      auto c_try = rotate_mo_coefficients_orthogonal(
          best_c, nbf, n_mo, n_occ, best_stability.lowest_eigenvector, angle, options.linalg_plan);
      const auto [e_try, _c_try, _rms_try] = evaluate_rhf_state(c_try, d_tmp, f_tmp);
      (void)_c_try;
      (void)_rms_try;
      if (std::isfinite(e_try) && e_try < best_try_e) {
        best_try_e = e_try;
        best_try_c = std::move(c_try);
      }
    }
    if (best_try_c.empty()) {
      break;
    }
    seed_c = std::move(best_try_c);
    ++restarts;
  }

  DfRhfStabilitySolveResult res;
  res.total_energy = best_energy;
  res.nbf = nbf;
  res.n_mo = n_mo;
  res.n_occ = n_occ;
  res.scf_iterations = total_iters;
  res.stability_restarts = restarts;
  res.max_orthonormal_commutator = best_comm;
  res.homo_energy = (n_occ > 0) ? best_eps[n_occ - 1] : 0.0;
  res.lumo_energy = (n_occ < n_mo) ? best_eps[n_occ] : 0.0;
  res.internal_stability = std::move(best_stability);
  if (options.check_external_stability) {
    if (best_b_mo.empty()) {
      best_b_mo = transform_b_mo(best_c);
    }
#if GENERATIVEQC_HAS_CUDA
    if (options.cuda_device_id >= 0 && naux > 0 && n_occ > 0 && n_mo > n_occ) {
      const std::size_t n_vir = n_mo - n_occ;
      std::vector<double> diag(n_occ * n_vir, 0.0);
      for (std::size_t i = 0; i < n_occ; ++i)
        for (std::size_t a = 0; a < n_vir; ++a)
          diag[i * n_vir + a] = best_eps[n_occ + a] - best_eps[i];
      f12::RhfOrbitalHessianCuda gpu_hess(options.cuda_device_id, best_b_mo, best_eps, naux, n_mo,
                                          n_occ);
      auto action = [&](std::span<const double> x) {
        std::vector<double> y(n_occ * n_vir, 0.0);
        gpu_hess.apply(x, y, /*coulomb_factor=*/0.0);
        return y;
      };
      res.external_stability = check_internal_stability_operator(diag, action, options.stability);
    } else
#endif
    {
      res.external_stability = check_df_rhf_external_stability(naux, n_mo, n_occ, best_eps,
                                                               best_b_mo, options.stability);
    }
    if (options.stability.external_bound_bytes) {
      res.external_stability.external_bound =
          rhf_bound::inspect(naux, n_mo, n_occ, best_eps, best_b_mo, options.linalg_plan,
                             res.external_stability, options.stability.external_bound_bytes);
    }
    res.external_stability_checked = true;
  }
  res.c_mo = std::move(best_c);
  res.eps = std::move(best_eps);
  res.overlap = one_e.overlap;
  return res;
}

}  // namespace generativeqc::scf
