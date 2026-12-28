#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace generativeqc::f12::detail {

// The adjoint of sym(C^T A C) w.r.t. C is 2 sym(A) C sym(seed).
// Project BOTH operands, even when A is symmetric only within roundoff.
// Only operates on private adjoint buffers, after the forward skew check.
inline void project_fock_adjoint(std::size_t n, std::span<double> hi, std::span<double> lo = {}) {
  if (hi.size() != n * n || (!lo.empty() && lo.size() != hi.size())) {
    throw std::invalid_argument("invalid Fock adjoint shape");
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const auto a = i * n + j, b = j * n + i;
      if (lo.empty()) {
        hi[a] = hi[b] = std::midpoint(hi[a], hi[b]);
        continue;
      }
      const double x = 0.5 * hi[a], y = 0.5 * hi[b];
      const double sum = x + y, v = sum - x;
      const double e = ((x - (sum - v)) + (y - v)) + std::midpoint(lo[a], lo[b]);
      hi[a] = hi[b] = sum + e;
      lo[a] = lo[b] = (sum - hi[a]) + e;
    }
  }
}

// The canonical eigenvector response maps L = C^T bar_C to the symmetric
// Fock adjoint within occupied and virtual spaces. A small antisymmetric
// seed can still matter after division by a resolved orbital gap. Clipping
// it before division breaks linearity under focal component weighting.
inline std::vector<double> canonical_rotation_density(std::span<const double> l,
                                                      std::span<const double> eps, std::size_t n,
                                                      std::size_t n_occ) {
  const bool square = n == 0 ? l.empty() : (l.size() / n == n && l.size() % n == 0);
  if (n_occ > n || eps.size() < n || !square) {
    throw std::invalid_argument("invalid F12 canonical response dimensions");
  }
  double scale = 1.0;
  for (double v : l) {
    if (!std::isfinite(v)) throw std::runtime_error("non-finite F12 orbital adjoint");
    scale = std::max(scale, std::abs(v));
  }
  std::vector<double> p_mo(l.size(), 0.0);
  for (std::size_t p = 0; p < n; ++p) {
    const std::size_t end = p < n_occ ? n_occ : n;
    for (std::size_t q = p + 1; q < end; ++q) {
      const double anti = l[p * n + q] - l[q * n + p];
      const double gap = eps[q] - eps[p];
      if (!std::isfinite(gap) || !std::isfinite(anti)) {
        throw std::runtime_error("non-finite F12 orbital rotation");
      }
      // Resolve rotations at the local scale of the two eigenvalues.
      // An absolute Hartree-only floor can split a high virtual multiplet
      // across the guard after a last-bit change in the physical Fock build.
      // Neither a remote core level nor the adjoint may set this scale.
      const double resolution = 1.0e-10 * std::max({1.0, std::abs(eps[p]), std::abs(eps[q])});
      if (std::abs(gap) <= resolution) {
        if (std::abs(anti) > 1.0e-8 * scale) {
          char msg[256];
          std::snprintf(msg, sizeof(msg),
                        "near-degenerate canonical orbitals with nonzero non-invariant F12 "
                        "gradient (p=%zu q=%zu n_occ=%zu denom=%.3e anti=%.3e l_scale=%.3e)",
                        p, q, n_occ, gap, anti, scale);
          throw std::runtime_error(msg);
        }
        continue;
      }
      p_mo[p * n + q] = p_mo[q * n + p] = 0.5 * anti / gap;
    }
  }
  return p_mo;
}

}  // namespace generativeqc::f12::detail
