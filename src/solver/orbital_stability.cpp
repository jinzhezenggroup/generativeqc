#include "solver/orbital_stability.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/density_fitting_metric.hpp"
#include "integrals/minao_basis.hpp"
#include "integrals/s_integrals.hpp"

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
    for (double v : matrix) scale = std::max(scale, std::abs(v));
    if (scale > 0.0 && std::isfinite(scale)) {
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
                            std::vector<double>& b_ao, const tensor::CpuLinalgPlan& plan) {
  const std::size_t naux = metric_factor.dimension;
  b_ao.assign(naux * nbf_sq, 0.0);
  if (!metric_factor.used_inverse_cholesky) {
    tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, metric_factor.inverse_square_root.data(),
                     three_center.data(), b_ao.data(), 1.0, 0.0, plan);
    return;
  }
  const double* w = metric_factor.inverse_square_root.data();
  for (std::size_t p = 0; p < naux; ++p) {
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
}

double vec_dot(std::span<const double> a, std::span<const double> b) {
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

double vec_norm(std::span<const double> v) { return std::sqrt(vec_dot(v, v)); }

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
  for (double v : ortho_comm) {
    max_val = std::max(max_val, std::abs(v));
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
    std::vector<double> v_vv(n_vir * n_vir, 0.0);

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

      // Exchange term 2: -sum_b B_ov[i, b] * (x^T * B_ov)[b, a] = -(ib|ja) x_{jb}.
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, x_spin, b_ov.data(), v_vv.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_vir, b_ov.data(), v_vv.data(), y_spin, -1.0, 1.0,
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
  std::vector<double> v_vv(n_vir * n_vir, 0.0);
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
    // Exchange term 2: -(ib|ja) x_{jb}
    tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_occ, trial_vec.data(), b_ov.data(), v_vv.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', n_occ, n_vir, n_vir, b_ov.data(), v_vv.data(), out.data(), -1.0, 1.0,
                     plan);
  }
  return out;
}

}  // namespace

UhfStabilityResult check_internal_stability_operator(std::span<const double> diagonal,
                                                     const StabilityMatrixAction& action,
                                                     const UhfStabilityOptions& options) {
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

  const auto one_e = integrals::build_integrals(orbital_system, false, false);
  const auto df =
      integrals::build_density_fitting_integrals(orbital_system, auxiliary_system, false, 0.0);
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
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  // Whitened AO three-center B[P, mu, nu].
  std::vector<double> b_ao;
  whiten_ao_three_center(metric_factor, df.three_center, nbf_sq, b_ao, options.linalg_plan);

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
  } else if (orbital_system.ecp_terms.empty()) {
    std::optional<integrals::MinaoBasisSource> source_opt;
    try {
      // Project atomic ANO MINAO occupied densities into the target AO basis via
      // P = S_tt^{-1} S_ts = X X^T S_ts using only integrals/ primitives so
      // solver/ retains a strict downward dependency boundary.
      source_opt = integrals::make_minao_basis_source(orbital_system);
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception&) {
      // Elements/bases outside MINAO coverage fall back cleanly to H_core.
    }
    if (source_opt.has_value() && !source_opt->occupations.empty()) {
      const auto& source = *source_opt;
      const std::size_t ns = source.occupations.size();
      std::vector<double> cross(nbf * ns, 0.0);
      integrals::cross_overlap(orbital_system, source.system, cross);
      std::vector<double> half(nbf * ns, 0.0), proj(nbf * ns, 0.0);
      tensor::cpu_gemm('T', 'N', nbf, ns, nbf, sym_inv_sqrt.data(), cross.data(), half.data(), 1.0,
                       0.0, options.linalg_plan);
      tensor::cpu_gemm('N', 'N', nbf, ns, nbf, sym_inv_sqrt.data(), half.data(), proj.data(), 1.0,
                       0.0, options.linalg_plan);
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
      for (std::size_t k = 0; k < nbf_sq; ++k) {
        proj_elec += d_minao[k] * one_e.overlap[k];
      }
      if (std::isfinite(proj_elec) && proj_elec > 1.0e-8) {
        const double fa_scale = static_cast<double>(n_occ_a) / proj_elec;
        const double fb_scale = static_cast<double>(n_occ_b) / proj_elec;
        minao_da.resize(nbf_sq);
        minao_db.resize(nbf_sq);
        for (std::size_t k = 0; k < nbf_sq; ++k) {
          minao_da[k] = fa_scale * d_minao[k];
          minao_db[k] = fb_scale * d_minao[k];
        }
        seed_da = &minao_da;
        seed_db = &minao_db;
      }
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
  auto evaluate_physical_state = [&](const std::vector<double>& ca_in,
                                     const std::vector<double>& cb_in, std::vector<double>& d_a_out,
                                     std::vector<double>& d_b_out, std::vector<double>& fa_out,
                                     std::vector<double>& fb_out) -> std::pair<double, double> {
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
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      if (n_occ_a > 0) {
        tensor::cpu_gemm('N', 'N', nbf, n_occ_a, nbf, bp, eval_c_occ_a.data(), eval_half_a.data(),
                         1.0, 0.0, options.linalg_plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_a, eval_half_a.data(), eval_half_a.data(),
                         eval_ka.data(), 1.0, 1.0, options.linalg_plan);
      }
      if (n_occ_b > 0) {
        tensor::cpu_gemm('N', 'N', nbf, n_occ_b, nbf, bp, eval_c_occ_b.data(), eval_half_b.data(),
                         1.0, 0.0, options.linalg_plan);
        tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ_b, eval_half_b.data(), eval_half_b.data(),
                         eval_kb.data(), 1.0, 1.0, options.linalg_plan);
      }
    }
    fa_out.resize(nbf_sq);
    fb_out.resize(nbf_sq);
    double elec = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fa_out[k] = one_e.hcore[k] + eval_j[k] - eval_ka[k];
      fb_out[k] = one_e.hcore[k] + eval_j[k] - eval_kb[k];
      elec += 0.5 * (d_a_out[k] * (one_e.hcore[k] + fa_out[k]) +
                     d_b_out[k] * (one_e.hcore[k] + fb_out[k]));
    }
    const double energy = one_e.nuclear_repulsion + elec;
    const double comm_a = orthonormal_physical_commutator_norm(
        fa_out, d_a_out, one_e.overlap, sym_inv_sqrt, nbf, options.linalg_plan);
    const double comm_b = orthonormal_physical_commutator_norm(
        fb_out, d_b_out, one_e.overlap, sym_inv_sqrt, nbf, options.linalg_plan);
    return {energy, std::max(comm_a, comm_b)};
  };

  for (std::size_t attempt = 0; attempt <= options.max_stability_restarts; ++attempt) {
    std::vector<double> d_a, d_b, fa, fb;

    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> diis_fa, diis_fb, diis_err;

    double prev_energy = std::numeric_limits<double>::quiet_NaN();
    double attempt_energy = 0.0;
    double attempt_comm = 0.0;
    bool converged = false;

    for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
      const auto [energy, max_comm] = evaluate_physical_state(c_a, c_b, d_a, d_b, fa, fb);

      const double delta_e = std::isfinite(prev_energy) ? std::abs(energy - prev_energy) : 1.0;
      prev_energy = energy;
      ++total_iters;

      if (iter > 1 && delta_e < options.scf_energy_tolerance &&
          max_comm < options.scf_orthonormal_commutator_tolerance) {
        // Canonicalize the converged Fock matrices and verify that the returned
        // orbitals themselves reproduce the converged energy and commutator
        // (guarding against non-Aufbau occupied-set switches at convergence).
        std::vector<double> ca_cand, cb_cand, eps_a_cand, eps_b_cand;
        diagonalize_fock(fa, ca_cand, eps_a_cand);
        diagonalize_fock(fb, cb_cand, eps_b_cand);
        std::vector<double> da_cand, db_cand, fa_cand, fb_cand;
        const auto [energy_cand, comm_cand] =
            evaluate_physical_state(ca_cand, cb_cand, da_cand, db_cand, fa_cand, fb_cand);
        if (std::isfinite(energy_cand) && std::isfinite(comm_cand) &&
            std::abs(energy_cand - energy) < options.scf_energy_tolerance &&
            comm_cand < options.scf_orthonormal_commutator_tolerance) {
          c_a = std::move(ca_cand);
          c_b = std::move(cb_cand);
          eps_a = std::move(eps_a_cand);
          eps_b = std::move(eps_b_cand);
          attempt_energy = energy_cand;
          attempt_comm = comm_cand;
          converged = true;
          break;
        }
      }

      // Build concatenated orthonormal error vector for coupled spin DIIS.
      auto build_err = [&](const std::vector<double>& f, const std::vector<double>& d) {
        std::vector<double> fd(nbf_sq, 0.0), fds(nbf_sq, 0.0), c(nbf_sq, 0.0), t(nbf_sq, 0.0),
            out(nbf_sq, 0.0);
        tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, f.data(), d.data(), fd.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fd.data(), one_e.overlap.data(), fds.data(), 1.0,
                         0.0, options.linalg_plan);
        for (std::size_t i = 0; i < nbf; ++i) {
          for (std::size_t j = 0; j < nbf; ++j) {
            c[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
          }
        }
        tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, c.data(), sym_inv_sqrt.data(), t.data(), 1.0, 0.0,
                         options.linalg_plan);
        tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, sym_inv_sqrt.data(), t.data(), out.data(), 1.0,
                         0.0, options.linalg_plan);
        return out;
      };
      auto ea = build_err(fa, d_a);
      auto eb = build_err(fb, d_b);
      ea.insert(ea.end(), eb.begin(), eb.end());

      const bool allow_diis = (attempt == 0) || (iter >= 5);
      if (allow_diis) {
        if (diis_fa.size() == kMaxDiis) {
          diis_fa.erase(diis_fa.begin());
          diis_fb.erase(diis_fb.begin());
          diis_err.erase(diis_err.begin());
        }
        diis_fa.push_back(fa);
        diis_fb.push_back(fb);
        diis_err.push_back(std::move(ea));
      }

      std::vector<double> fa_use = fa;
      std::vector<double> fb_use = fb;
      if (allow_diis && diis_fa.size() >= 2) {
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
          max_diag = std::max(max_diag, std::abs(bmat[i * dim + i]));
        }
        // Normalize the Pulay B-block by its diagonal scale so DIIS remains
        // well-conditioned even when ||e|| < 1e-8 (where ||e||^2 < 1e-16).
        const double inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) {
            bmat[i * dim + j] *= inv_scale;
          }
          bmat[i * dim + m] = -1.0;
          bmat[m * dim + i] = -1.0;
        }
        rhs[m] = -1.0;
        if (solve_linear_system(bmat, rhs, dim)) {
          std::fill(fa_use.begin(), fa_use.end(), 0.0);
          std::fill(fb_use.begin(), fb_use.end(), 0.0);
          for (std::size_t i = 0; i < m; ++i) {
            const double w = rhs[i];
            for (std::size_t k = 0; k < nbf_sq; ++k) {
              fa_use[k] += w * diis_fa[i][k];
              fb_use[k] += w * diis_fb[i][k];
            }
          }
        }
      }
      diagonalize_fock(fa_use, c_a, eps_a);
      diagonalize_fock(fb_use, c_b, eps_b);
    }

    if (!converged) {
      if (have_best) {
        break;
      }
      throw std::runtime_error("DF-UHF failed to satisfy orthonormal commutator convergence");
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

      attempt_stability = check_df_uhf_internal_stability(naux, n_mo, n_occ_a, n_occ_b, eps_a,
                                                          eps_b, b_mo_a, b_mo_b, options.stability);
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
        const auto [e_try, _comm_try] =
            evaluate_physical_state(ca_try, cb_try, eval_d_a, eval_d_b, fa, fb);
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

  const auto one_e = integrals::build_integrals(orbital_system, false, false);
  const auto df =
      integrals::build_density_fitting_integrals(orbital_system, auxiliary_system, false, 0.0);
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
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t col = 0; col < n_mo; ++col) {
      const std::size_t k = kept[col];
      ortho[mu * n_mo + col] = s_eig.vectors[mu * nbf + k] / std::sqrt(s_eig.values[k]);
    }
  }

  std::vector<double> b_ao;
  whiten_ao_three_center(metric_factor, df.three_center, nbf_sq, b_ao, options.linalg_plan);

  auto diagonalize_fock = [&](const std::vector<double>& fock, std::vector<double>& c_mo,
                              std::vector<double>& eps) {
    std::vector<double> tmp(nbf * n_mo, 0.0), f_ortho(n_mo * n_mo, 0.0);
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
    const auto eig = symmetric_eigen_precise(std::move(f_ortho), n_mo, options.linalg_plan);
    eps = eig.values;
    c_mo.assign(nbf * n_mo, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, n_mo, n_mo, ortho.data(), eig.vectors.data(), c_mo.data(), 1.0,
                     0.0, options.linalg_plan);
  };

  std::vector<double> eval_c_occ(nbf * n_occ, 0.0), eval_aux_q(naux, 0.0);
  std::vector<double> eval_j(nbf_sq, 0.0), eval_k(nbf_sq, 0.0), eval_half(nbf * n_occ, 0.0);
  auto evaluate_rhf_state = [&](const std::vector<double>& c_in, std::vector<double>& d_out,
                                std::vector<double>& f_out) -> std::pair<double, double> {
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
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, bp, eval_c_occ.data(), eval_half.data(), 1.0, 0.0,
                       options.linalg_plan);
      tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, eval_half.data(), eval_half.data(), eval_k.data(),
                       1.0, 1.0, options.linalg_plan);
    }
    f_out.resize(nbf_sq);
    double elec = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      f_out[k] = one_e.hcore[k] + 2.0 * eval_j[k] - eval_k[k];
      elec += d_out[k] * (one_e.hcore[k] + f_out[k]);
    }
    const double energy = one_e.nuclear_repulsion + elec;
    const double comm = orthonormal_physical_commutator_norm(
        f_out, d_out, one_e.overlap, sym_inv_sqrt, nbf, options.linalg_plan);
    return {energy, comm};
  };

  auto build_rhf_diis_err = [&](const std::vector<double>& f, const std::vector<double>& d) {
    std::vector<double> fd(nbf_sq, 0.0), fds(nbf_sq, 0.0), c(nbf_sq, 0.0), t(nbf_sq, 0.0),
        out(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, f.data(), d.data(), fd.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, fd.data(), one_e.overlap.data(), fds.data(), 1.0, 0.0,
                     options.linalg_plan);
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t j = 0; j < nbf; ++j) {
        c[i * nbf + j] = fds[i * nbf + j] - fds[j * nbf + i];
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, c.data(), sym_inv_sqrt.data(), t.data(), 1.0, 0.0,
                     options.linalg_plan);
    tensor::cpu_gemm('T', 'N', nbf, nbf, nbf, sym_inv_sqrt.data(), t.data(), out.data(), 1.0, 0.0,
                     options.linalg_plan);
    return out;
  };

  // Initial guess: optional warm-start AO spin-orbital density or core Hamiltonian.
  std::vector<double> c_mo, eps;
  if (options.initial_density != nullptr) {
    if (options.initial_density->size() != nbf_sq) {
      throw std::invalid_argument("DF-RHF warm-start density size mismatch");
    }
    std::vector<double> aux_q(naux, 0.0), jmat(nbf_sq, 0.0), kmat(nbf_sq, 0.0), tmp(nbf_sq, 0.0);
    tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), options.initial_density->data(), aux_q.data(),
                     1.0, 0.0, options.linalg_plan);
    tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), aux_q.data(), jmat.data(), 1.0, 0.0,
                     options.linalg_plan);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, bp, options.initial_density->data(), tmp.data(),
                       1.0, 0.0, options.linalg_plan);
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

  auto converge_from = [&](std::vector<double> c_start, bool damped_polish,
                           std::vector<double>& c_out, std::vector<double>& eps_out, double& e_out,
                           double& comm_out) -> bool {
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> diis_f, diis_err;
    std::vector<double> c_cur = std::move(c_start), eps_cur, d_cur, f_cur, f_prev;
    double prev_energy = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t iter = 1; iter <= options.scf_max_iterations; ++iter) {
      const auto [energy, comm] = evaluate_rhf_state(c_cur, d_cur, f_cur);
      const double delta_e = std::isfinite(prev_energy) ? std::abs(energy - prev_energy) : 1.0;
      prev_energy = energy;
      ++total_iters;
      if (iter > 1 && delta_e < options.scf_energy_tolerance &&
          comm < options.scf_orthonormal_commutator_tolerance) {
        std::vector<double> c_cand, eps_cand, d_cand, f_cand;
        diagonalize_fock(f_cur, c_cand, eps_cand);
        const auto [e_cand, comm_cand] = evaluate_rhf_state(c_cand, d_cand, f_cand);
        if (std::isfinite(e_cand) && std::isfinite(comm_cand) &&
            std::abs(e_cand - energy) < options.scf_energy_tolerance &&
            comm_cand < options.scf_orthonormal_commutator_tolerance) {
          c_out = std::move(c_cand);
          eps_out = std::move(eps_cand);
          e_out = e_cand;
          comm_out = comm_cand;
          return true;
        }
      }
      const bool in_damped_warmup = damped_polish && iter <= 15;
      std::vector<double> f_use = f_cur;
      if (in_damped_warmup) {
        if (!f_prev.empty()) {
          for (std::size_t k = 0; k < nbf_sq; ++k) {
            f_use[k] = 0.5 * f_cur[k] + 0.5 * f_prev[k];
          }
        }
        f_prev = f_use;
      } else {
        auto err = build_rhf_diis_err(f_cur, d_cur);
        const bool allow_diis = !damped_polish || iter > 15;
        if (allow_diis) {
          if (diis_f.size() == kMaxDiis) {
            diis_f.erase(diis_f.begin());
            diis_err.erase(diis_err.begin());
          }
          diis_f.push_back(f_cur);
          diis_err.push_back(std::move(err));
          if (diis_f.size() >= 2) {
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
              max_diag = std::max(max_diag, std::abs(bmat[i * dim + i]));
            }
            const double inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;
            for (std::size_t i = 0; i < m; ++i) {
              for (std::size_t j = 0; j < m; ++j) bmat[i * dim + j] *= inv_scale;
              bmat[i * dim + m] = -1.0;
              bmat[m * dim + i] = -1.0;
            }
            rhs[m] = -1.0;
            if (solve_linear_system(bmat, rhs, dim)) {
              std::fill(f_use.begin(), f_use.end(), 0.0);
              for (std::size_t i = 0; i < m; ++i) {
                const double w = rhs[i];
                for (std::size_t k = 0; k < nbf_sq; ++k) f_use[k] += w * diis_f[i][k];
              }
            }
          }
        }
      }
      diagonalize_fock(f_use, c_cur, eps_cur);
    }
    return false;
  };

  auto transform_b_mo = [&](const std::vector<double>& c_in) {
    std::vector<double> b_mo(naux * n_mo * n_mo, 0.0);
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
    bool ok = converge_from(seed_c, /*damped_polish=*/false, c_conv, eps_conv, e_conv, comm_conv);
    // If unconstrained DIIS failed (including on the initial solve) or jumped back onto a
    // higher-energy saddle after a downhill step, retry from the same determinant with damped
    // Fock mixing warmup (#3528).
    if (!ok || (have_best && e_conv >= best_energy - 1.0e-12)) {
      std::vector<double> c_damp, eps_damp;
      double e_damp = 0.0, comm_damp = 0.0;
      if (converge_from(seed_c, /*damped_polish=*/true, c_damp, eps_damp, e_damp, comm_damp) &&
          (!have_best || e_damp < best_energy)) {
        ok = true;
        c_conv = std::move(c_damp);
        eps_conv = std::move(eps_damp);
        e_conv = e_damp;
        comm_conv = comm_damp;
      }
    }
    if (!ok) {
      if (have_best) break;
      throw std::runtime_error("DF-RHF failed to satisfy orthonormal commutator convergence");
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
      stab =
          check_df_rhf_internal_stability(naux, n_mo, n_occ, eps_conv, b_mo_cur, options.stability);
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
      const auto [e_try, _c_try] = evaluate_rhf_state(c_try, d_tmp, f_tmp);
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
    res.external_stability =
        check_df_rhf_external_stability(naux, n_mo, n_occ, best_eps, best_b_mo, options.stability);
    res.external_stability_checked = true;
  }
  res.c_mo = std::move(best_c);
  res.eps = std::move(best_eps);
  return res;
}

}  // namespace generativeqc::scf
