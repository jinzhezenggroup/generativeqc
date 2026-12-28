#pragma once
// An optional sign certificate on the final whitened DF-RHF inputs.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

#include "core/finite_reductions.hpp"
#include "solver/orbital_stability.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf::rhf_bound {
using std::size_t;
using std::span;
using std::vector;
using tensor::CpuLinalgPlan;
using Report = RhfExternalBound;
using Outcome = Report::Outcome;

// Bounds below keep all products in range, including on 32-bit hosts.
inline size_t workspace(size_t k, size_t m, size_t o) {
  if (!k || k > 4096 || !o || o >= m || m > 1024 || o * (m - o) > 8192 ||
      k > (1ULL << 27) / (m * m))
    return 0;
  const size_t v = m - o, n = o * v;
  // Reserve one additional n x n LAPACKE row-major conversion buffer.
  const size_t peak =
      n * n + std::max({k * n, k * (o + v * v) + o * v * v, n * n + n + m * m, 2 * n * n});
  return peak * sizeof(double);
}

inline double max_abs(span<const double> x) {
  double m = 0;
  for (double a : x) {
    if (!std::isfinite(a)) throw std::invalid_argument("nonfinite DF external audit");
    m = std::max(m, std::abs(a));
  }
  return m;
}
// Input is exactly the converged whitened B[P,p,q] used by the external solver.
// The two exchange contractions are formed separately, without a Coulomb term.
inline vector<double> assemble(size_t k, size_t m, size_t o, span<const double> eps,
                               span<const double> b, const CpuLinalgPlan& plan) {
  if (!workspace(k, m, o) || eps.size() != m || b.size() != k * m * m || b.size() > (1ULL << 27))
    throw std::invalid_argument("unsupported DF external audit shape");
  max_abs(eps);
  max_abs(b);
  const size_t v = m - o, n = o * v;
  vector<double> h(n * n);
  {
    vector<double> ov(k * n);
    for (size_t p = 0; p < k; p++)
      for (size_t i = 0; i < o; i++)
        std::copy_n(b.data() + (p * m + i) * m + o, v, ov.data() + p * n + i * v);
    tensor::cpu_gemm('T', 'N', n, n, k, ov.data(), ov.data(), h.data(), -1., 0., plan);
    // Convert -(ia|jb) into -(ib|ja) in each (i,j) block.
    for (size_t i = 0; i < o; i++)
      for (size_t j = 0; j < o; j++)
        for (size_t a = 0; a < v; a++)
          for (size_t t = 0; t < a; t++)
            std::swap(h[(i * v + a) * n + j * v + t], h[(i * v + t) * n + j * v + a]);
  }
  // The second contraction needs only one occupied panel at a time.
  // Retain H and the VV block, never a second n x n exchange matrix.
  vector<double> oi(k * o), vv(k * v * v), g(o * v * v);
  for (size_t p = 0; p < k; ++p)
    for (size_t a = 0; a < v; ++a)
      std::copy_n(b.data() + (p * m + o + a) * m + o, v, vv.data() + (p * v + a) * v);
  for (size_t i = 0; i < o; ++i) {
    for (size_t p = 0; p < k; ++p) std::copy_n(b.data() + (p * m + i) * m, o, oi.data() + p * o);
    tensor::cpu_gemm('T', 'N', o, v * v, k, oi.data(), vv.data(), g.data(), 1., 0., plan);
    for (size_t a = 0; a < v; ++a) {
      const size_t row = i * v + a;
      for (size_t j = 0; j < o; ++j)
        for (size_t t = 0; t < v; ++t) h[row * n + j * v + t] -= g[(j * v + a) * v + t];
      h[row * n + row] += eps[o + a] - eps[i];
    }
  }
  max_abs(h);
  return h;
}
// Test a strictly positive shift. A failed factorization gives no conclusion.
// Compare H - shift I with L L^T over every entry, including the complement.
// This numerical check is limited to the supplied FP64 MO integrals.
inline Report inspect_impl(size_t k, size_t m, size_t o, span<const double> eps,
                           span<const double> b, const CpuLinalgPlan& plan) {
  constexpr double shift = 1e-4;
  auto h = assemble(k, m, o, eps, b, plan);
  const size_t n = o * (m - o);
  Report r{};
  r.dimension = n;
  double diag = 0;
  bool skew_finite = true;
  bool diag_finite = true;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < i; j++) {
      auto &x = h[i * n + j], &y = h[j * n + i];
      skew_finite &= core::update_finite_max_abs(r.skew, x - y);
      x = y = x * .5 + y * .5;
    }
    h[i * n + i] -= shift;
    diag_finite &= core::update_finite_max_abs(diag, h[i * n + i]);
  }
  if (!skew_finite || !diag_finite || !std::isfinite(diag) || r.skew > 1e-9) {
    throw std::runtime_error("asymmetric external Hessian");
  }
  vector<double> l = h;
  r.pivot = tensor::cpu_cholesky_lower(l.data(), n, plan);
  if (r.pivot < 0 || size_t(r.pivot) > n) throw std::runtime_error("bad external factorization");
  if (r.pivot) {
    r.outcome = Outcome::NonpositivePivot;
    return r;
  }
  double row_sq = 0;
  for (size_t i = 0; i < n; i++) {
    if (!(l[i * n + i] > 0)) throw std::runtime_error("bad audit pivot");
    double sum = 0;
    for (size_t j = 0; j <= i; j++) sum += l[i * n + j] * l[i * n + j];
    row_sq = std::max(row_sq, sum);
    std::fill(l.data() + i * n + i + 1, l.data() + (i + 1) * n, 0.);
  }
  max_abs(l);
  tensor::cpu_syrk('L', 'N', n, n, l.data(), h.data(), -1., 1., plan);
  vector<double> rows(n);
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j <= i; j++) {
      double a = std::abs(h[i * n + j]);
      rows[i] += a;
      if (j != i) rows[j] += a;
    }
  r.reconstruction = max_abs(rows);
  // Bound a signed DF dot product by the largest squared column norm,
  // including deep core entries. Avoid scaling all P by a single large outlier.
  vector<double> norm_sq(m * m);
  for (size_t p = 0; p < k; p++)
    for (size_t t = 0; t < m * m; t++) {
      const double a = b[p * m * m + t];
      norm_sq[t] += a * a;
    }
  const double max_norm_sq = max_abs(norm_sq);
  // Conservative FP64 screening allowance for both exchange dot products,
  // diagonal differences and residual SYRK. Do not use the Ritz value as a bound.
  r.rounding = 16. * std::numeric_limits<double>::epsilon() * n *
                   ((k + 4.) * 2. * max_norm_sq + 2. * max_abs(eps) + diag + (n + 3.) * row_sq) +
               n * r.skew;
  r.lower = shift - r.rounding - r.reconstruction;
  if (!std::isfinite(r.lower)) throw std::runtime_error("invalid audit residual");

  r.outcome = r.lower > 0. ? Outcome::Positive : Outcome::Unresolved;
  return r;
}

// A positive Ritz value alone never enters the acceptance test. Only run on
// inconclusive, finite external searches. A negative direction remains binding.
inline Report inspect(size_t k, size_t m, size_t o, span<const double> eps, span<const double> b,
                      const CpuLinalgPlan& plan, const UhfStabilityResult& search, size_t bytes) {
  if (!bytes) return {};
  Report r;
  r.outcome = Outcome::NotApplicable;
  if (search.status != OrbitalStabilityStatus::InconclusiveSubspaceLimit ||
      search.full_space_certified || !search.searched_subspace_dim ||
      search.lowest_eigenvalue <= 0.)
    return r;
  r.outcome = Outcome::Invalid;
  const size_t need = workspace(k, m, o);
  if (!need || eps.size() != m || b.size() != k * m * m ||
      search.total_rotation_dim != o * (m - o) ||
      search.searched_subspace_dim > search.total_rotation_dim ||
      !std::isfinite(search.lowest_eigenvalue) || !std::isfinite(search.residual_norm) ||
      search.residual_norm < 0. || std::fegetround() != FE_TONEAREST)
    return r;
  r.dimension = o * (m - o);
  r.workspace_bytes = need;
  constexpr size_t kMaxAuditWorkspaceBytes = size_t{1} << 30;
  if (std::min(bytes, kMaxAuditWorkspaceBytes) < need) {
    r.outcome = Outcome::Budget;
    return r;
  }
  try {
    auto checked = inspect_impl(k, m, o, eps, b, plan);
    checked.workspace_bytes = need;
    // Inconsistent search/certificate data are not usable as evidence.
    if (checked.outcome == Outcome::Positive &&
        checked.lower > search.lowest_eigenvalue + search.residual_norm)
      return r;
    return checked;
  } catch (const std::bad_alloc&) {
    r.outcome = Outcome::Budget;
  } catch (const std::invalid_argument&) {
    r.outcome = Outcome::Invalid;
  } catch (const std::runtime_error&) {
    r.outcome = Outcome::Invalid;
  }
  return r;
}
}  // namespace generativeqc::scf::rhf_bound
