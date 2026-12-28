#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12::detail {

struct CabsProjectorMatrix {
  std::vector<double> hi;
  std::vector<double> lo;
};

namespace cabs_projector {

inline void add(double& hi, double& lo, double value) {
  const double sum = hi + value;
  const double part = sum - hi;
  const double error = (hi - (sum - part)) + (value - part);
  const double correction = lo + error;
  hi = sum + correction;
  lo = (sum - hi) + correction;
}

inline double max_abs(std::span<const double> values) {
  double result = 0.0;
  for (double value : values) {
    if (!std::isfinite(value)) return std::numeric_limits<double>::infinity();
    result = std::max(result, std::abs(value));
  }
  return result;
}

inline void symmetrize(CabsProjectorMatrix& matrix, std::size_t n) {
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t col = row + 1; col < n; ++col) {
      const std::size_t upper = row * n + col;
      const std::size_t lower = col * n + row;
      double hi = 0.5 * matrix.hi[upper];
      double lo = 0.5 * matrix.lo[upper] + 0.5 * matrix.lo[lower];
      add(hi, lo, 0.5 * matrix.hi[lower]);
      matrix.hi[upper] = matrix.hi[lower] = hi;
      matrix.lo[upper] = matrix.lo[lower] = lo;
    }
  }
}

}  // namespace cabs_projector

// Solve S_oo X = rhs with a shared Cholesky factor and compensated residuals. Keeping X in
// two words lets the caller use it in a Schur complement or overlap cotangent before rounding.
template <typename GemmHiLo>
[[nodiscard]] CabsProjectorMatrix solve_cabs_obs_overlap(
    std::span<const double> overlap_ri, std::size_t n_obs_ao, std::size_t n_ri_ao,
    std::span<const double> rhs_hi, std::span<const double> rhs_lo, std::size_t n_rhs,
    const tensor::CpuLinalgPlan& plan, const GemmHiLo& gemm_hilo) {
  if (n_obs_ao == 0 || n_obs_ao > n_ri_ao || overlap_ri.size() != n_ri_ao * n_ri_ao ||
      rhs_hi.size() != n_obs_ao * n_rhs || (!rhs_lo.empty() && rhs_lo.size() != rhs_hi.size())) {
    throw std::invalid_argument("invalid dimensions for CABS OBS overlap solve");
  }
  if (n_rhs == 0) return {};

  std::vector<double> s_oo(n_obs_ao * n_obs_ao);
  double overlap_norm = 0.0;
  for (std::size_t row = 0; row < n_obs_ao; ++row) {
    double row_sum = 0.0;
    for (std::size_t col = 0; col < n_obs_ao; ++col) {
      const double value =
          0.5 * overlap_ri[row * n_ri_ao + col] + 0.5 * overlap_ri[col * n_ri_ao + row];
      s_oo[row * n_obs_ao + col] = value;
      row_sum += std::abs(value);
    }
    overlap_norm = std::max(overlap_norm, row_sum);
  }
  auto cholesky = s_oo;
  if (tensor::cpu_cholesky_lower(cholesky.data(), n_obs_ao, plan) != 0) {
    throw std::runtime_error("CABS OBS overlap solve requires a positive-definite overlap");
  }
  const auto solve_cholesky = [&](std::vector<double>& rhs) {
    tensor::cpu_trsm('L', 'L', 'N', 'N', n_obs_ao, n_rhs, cholesky.data(), rhs.data(), 1.0, plan);
    tensor::cpu_trsm('L', 'L', 'T', 'N', n_obs_ao, n_rhs, cholesky.data(), rhs.data(), 1.0, plan);
  };

  CabsProjectorMatrix solution{{rhs_hi.begin(), rhs_hi.end()},
                               std::vector<double>(rhs_hi.size(), 0.0)};
  CabsProjectorMatrix residual{std::vector<double>(rhs_hi.size()),
                               std::vector<double>(rhs_hi.size())};
  solve_cholesky(solution.hi);
  const double rhs_scale = cabs_projector::max_abs(rhs_hi);
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const double residual_roundoff = 32.0 * static_cast<double>(n_obs_ao) * eps * eps;
  for (int refinement = 0; refinement < 6; ++refinement) {
    std::copy(rhs_hi.begin(), rhs_hi.end(), residual.hi.begin());
    if (rhs_lo.empty()) {
      std::fill(residual.lo.begin(), residual.lo.end(), 0.0);
    } else {
      std::copy(rhs_lo.begin(), rhs_lo.end(), residual.lo.begin());
    }
    gemm_hilo(false, false, n_obs_ao, n_rhs, n_obs_ao, -1.0, s_oo.data(), nullptr, n_obs_ao,
              solution.hi.data(), solution.lo.data(), n_rhs, 1.0, residual.hi.data(),
              residual.lo.data(), n_rhs);
    const double residual_scale = cabs_projector::max_abs(residual.hi);
    const double solution_scale = cabs_projector::max_abs(solution.hi);
    if (!std::isfinite(residual_scale) || !std::isfinite(solution_scale)) break;
    if (residual_scale <= residual_roundoff * (rhs_scale + overlap_norm * solution_scale)) {
      return solution;
    }

    solve_cholesky(residual.hi);
    for (std::size_t index = 0; index < solution.hi.size(); ++index) {
      cabs_projector::add(solution.hi[index], solution.lo[index], residual.hi[index]);
    }
  }
  throw std::runtime_error("CABS OBS overlap solve did not converge under refinement");
}

struct AccurateCabsProjector {
  tensor::CpuSymmetricEigenResult cabs_eig;
  std::vector<std::size_t> kept_cabs;
  std::vector<double> projector_hi;
  std::vector<double> projector_lo;
  std::vector<double> v_cabs;
  std::vector<double> v_cabs_lo;
  std::vector<double> c_cabs_top;
  std::vector<double> c_cabs_top_lo;
};

// Use the OBS AO span to form P = S_oo^-1 S_ox and the projected overlap S_xx - S_ox^T P.
// Only eigenvalues strictly above the caller's cutoff are normalized in the CABS frame.
template <typename GemmHiLo, typename SymmetricEigen>
[[nodiscard]] AccurateCabsProjector build_accurate_cabs_projector(
    std::span<const double> overlap_ri, std::size_t n_obs_ao, std::size_t n_cabs_ao,
    double eigenvalue_cutoff, const tensor::CpuLinalgPlan& plan, const GemmHiLo& gemm_hilo,
    const SymmetricEigen& symmetric_eigen) {
  const std::size_t n_ri_ao = n_obs_ao + n_cabs_ao;
  if (n_obs_ao == 0 || overlap_ri.size() != n_ri_ao * n_ri_ao ||
      !std::isfinite(eigenvalue_cutoff) || eigenvalue_cutoff < 0.0) {
    throw std::invalid_argument("invalid dimensions or eigenvalue cutoff for CABS projection");
  }
  if (n_cabs_ao == 0) return {};

  std::vector<double> s_ox(n_obs_ao * n_cabs_ao);
  for (std::size_t row = 0; row < n_obs_ao; ++row) {
    for (std::size_t col = 0; col < n_cabs_ao; ++col) {
      s_ox[row * n_cabs_ao + col] = 0.5 * overlap_ri[row * n_ri_ao + n_obs_ao + col] +
                                    0.5 * overlap_ri[(n_obs_ao + col) * n_ri_ao + row];
    }
  }
  auto projector =
      solve_cabs_obs_overlap(overlap_ri, n_obs_ao, n_ri_ao, s_ox, {}, n_cabs_ao, plan, gemm_hilo);

  const std::size_t cabs_square = n_cabs_ao * n_cabs_ao;
  CabsProjectorMatrix s_perp{std::vector<double>(cabs_square), std::vector<double>(cabs_square)};
  for (std::size_t row = 0; row < n_cabs_ao; ++row) {
    std::copy_n(overlap_ri.data() + (n_obs_ao + row) * n_ri_ao + n_obs_ao, n_cabs_ao,
                s_perp.hi.data() + row * n_cabs_ao);
  }
  gemm_hilo(true, false, n_cabs_ao, n_cabs_ao, n_obs_ao, -1.0, s_ox.data(), nullptr, n_cabs_ao,
            projector.hi.data(), projector.lo.data(), n_cabs_ao, 1.0, s_perp.hi.data(),
            s_perp.lo.data(), n_cabs_ao);
  cabs_projector::symmetrize(s_perp, n_cabs_ao);
  auto spectrum = symmetric_eigen(s_perp.hi, n_cabs_ao, plan);

  // Refine the low subspace as a block. The smaller Rayleigh matrix resolves its spectrum
  // on the scale of the small eigenvalues and rotates clusters without dividing by their gaps.
  const double ritz_limit = std::max(1.0e-4, eigenvalue_cutoff);
  const double boundary_gap =
      64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, spectrum.values.back());
  const auto low_end =
      std::upper_bound(spectrum.values.begin(), spectrum.values.end(), ritz_limit + boundary_gap);
  std::size_t n_low = static_cast<std::size_t>(low_end - spectrum.values.begin());
  while (n_low > 0 && n_low < n_cabs_ao &&
         spectrum.values[n_low] - spectrum.values[n_low - 1] <= boundary_gap) {
    ++n_low;
  }
  CabsProjectorMatrix refined_vectors;
  if (n_low > 0) {
    const std::size_t low_rect = n_cabs_ao * n_low;
    CabsProjectorMatrix image{std::vector<double>(low_rect), std::vector<double>(low_rect)};
    gemm_hilo(false, false, n_cabs_ao, n_low, n_cabs_ao, 1.0, s_perp.hi.data(), s_perp.lo.data(),
              n_cabs_ao, spectrum.vectors.data(), nullptr, n_cabs_ao, 0.0, image.hi.data(),
              image.lo.data(), n_low);
    CabsProjectorMatrix rayleigh{std::vector<double>(n_low * n_low),
                                 std::vector<double>(n_low * n_low)};
    gemm_hilo(true, false, n_low, n_low, n_cabs_ao, 1.0, spectrum.vectors.data(), nullptr,
              n_cabs_ao, image.hi.data(), image.lo.data(), n_low, 0.0, rayleigh.hi.data(),
              rayleigh.lo.data(), n_low);
    cabs_projector::symmetrize(rayleigh, n_low);
    auto refined = symmetric_eigen(std::move(rayleigh.hi), n_low, plan);
    refined_vectors.hi.resize(low_rect);
    refined_vectors.lo.resize(low_rect);
    gemm_hilo(false, false, n_cabs_ao, n_low, n_low, 1.0, spectrum.vectors.data(), nullptr,
              n_cabs_ao, refined.vectors.data(), nullptr, n_low, 0.0, refined_vectors.hi.data(),
              refined_vectors.lo.data(), n_low);
    std::copy(refined.values.begin(), refined.values.end(), spectrum.values.begin());
    for (std::size_t row = 0; row < n_cabs_ao; ++row) {
      std::copy_n(refined_vectors.hi.data() + row * n_low, n_low,
                  spectrum.vectors.data() + row * n_cabs_ao);
    }
  }

  AccurateCabsProjector frame;
  frame.cabs_eig = std::move(spectrum);
  frame.projector_hi = std::move(projector.hi);
  frame.projector_lo = std::move(projector.lo);
  for (std::size_t mode = 0; mode < n_cabs_ao; ++mode) {
    if (frame.cabs_eig.values[mode] > eigenvalue_cutoff) frame.kept_cabs.push_back(mode);
  }

  const std::size_t n_cabs = frame.kept_cabs.size();
  frame.v_cabs.resize(n_cabs_ao * n_cabs);
  frame.v_cabs_lo.resize(n_cabs_ao * n_cabs);
  for (std::size_t col = 0; col < n_cabs; ++col) {
    const std::size_t mode = frame.kept_cabs[col];
    const double lambda = frame.cabs_eig.values[mode];
    const double root = std::sqrt(lambda);
    const double root_lo = std::fma(-root, root, lambda) / (2.0 * root);
    for (std::size_t row = 0; row < n_cabs_ao; ++row) {
      const double u_hi = frame.cabs_eig.vectors[row * n_cabs_ao + mode];
      const double u_lo = mode < n_low ? refined_vectors.lo[row * n_low + mode] : 0.0;
      double hi = u_hi / root;
      const double remainder = std::fma(-hi, root, u_hi);
      double lo = 0.0;
      cabs_projector::add(hi, lo, std::fma(-hi, root_lo, remainder + u_lo) / root);
      frame.v_cabs[row * n_cabs + col] = hi;
      frame.v_cabs_lo[row * n_cabs + col] = lo;
    }
  }
  frame.c_cabs_top.resize(n_obs_ao * n_cabs);
  frame.c_cabs_top_lo.resize(n_obs_ao * n_cabs);
  if (n_cabs > 0) {
    gemm_hilo(false, false, n_obs_ao, n_cabs, n_cabs_ao, -1.0, frame.projector_hi.data(),
              frame.projector_lo.data(), n_cabs_ao, frame.v_cabs.data(), frame.v_cabs_lo.data(),
              n_cabs, 0.0, frame.c_cabs_top.data(), frame.c_cabs_top_lo.data(), n_cabs);
  }
  return frame;
}

}  // namespace generativeqc::f12::detail
