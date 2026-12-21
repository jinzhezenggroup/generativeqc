#include "core/periodic_cell.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace generativeqc::core {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kMinimumDeterminantRatio = 1.0e-12;
constexpr double kMinimumVolumeBohr3 = 1.0e-12;
constexpr double kZeroDistanceSquaredEps = 1.0e-16;
constexpr std::int64_t kMaxSearchBoxCells = 8000000;

double vec3_norm(const std::array<double, 3>& v) noexcept {
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

double smooth_quintic_weight(double delta, double tol) noexcept {
  if (tol <= 0.0) {
    return delta <= 0.0 ? 1.0 : 0.0;
  }
  const double x = std::clamp(delta / tol, 0.0, 1.0);
  const double x2 = x * x;
  const double x3 = x2 * x;
  return std::max(0.0, 1.0 - x3 * (10.0 - 15.0 * x + 6.0 * x2));
}

double smooth_quintic_weight_derivative(double delta, double tol) noexcept {
  if (tol <= 0.0 || delta <= 0.0 || delta >= tol) {
    return 0.0;
  }
  const double x = delta / tol;
  const double omx = 1.0 - x;
  return (-30.0 * x * x * omx * omx) / tol;
}

bool checked_box_volume(const std::array<std::int32_t, 3>& bounds,
                        std::int64_t& cell_count) noexcept {
  std::int64_t count = 1;
  for (int axis = 0; axis < 3; ++axis) {
    const std::int64_t extent = 2 * static_cast<std::int64_t>(bounds[axis]) + 1;
    if (extent <= 0 || count > std::numeric_limits<std::int64_t>::max() / extent) {
      return false;
    }
    count *= extent;
  }
  cell_count = count;
  return true;
}

}  // namespace

bool PeriodicCell::create(const std::array<double, 9>& lattice_bohr, const std::array<bool, 3>& pbc,
                          PeriodicCell& out, std::string& error) {
  if (!(pbc[0] && pbc[1] && pbc[2])) {
    error = "partial or non-periodic boundary flags are not supported; 3-D periodicity is required";
    return false;
  }
  for (double entry : lattice_bohr) {
    if (!std::isfinite(entry)) {
      error = "periodic lattice contains NaN or infinity";
      return false;
    }
  }

  const std::array<double, 3> a{lattice_bohr[0], lattice_bohr[1], lattice_bohr[2]};
  const std::array<double, 3> b{lattice_bohr[3], lattice_bohr[4], lattice_bohr[5]};
  const std::array<double, 3> c{lattice_bohr[6], lattice_bohr[7], lattice_bohr[8]};
  const double norm_a = vec3_norm(a);
  const double norm_b = vec3_norm(b);
  const double norm_c = vec3_norm(c);
  if (!(norm_a > 0.0) || !(norm_b > 0.0) || !(norm_c > 0.0) || !std::isfinite(norm_a) ||
      !std::isfinite(norm_b) || !std::isfinite(norm_c)) {
    error = "periodic lattice vectors must be finite and nonzero";
    return false;
  }

  // Cofactors of row-major L: row0 = b x c, row1 = c x a, row2 = a x b.
  const std::array<double, 3> c0{b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2],
                                 b[0] * c[1] - b[1] * c[0]};
  const std::array<double, 3> c1{c[1] * a[2] - c[2] * a[1], c[2] * a[0] - c[0] * a[2],
                                 c[0] * a[1] - c[1] * a[0]};
  const std::array<double, 3> c2{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                 a[0] * b[1] - a[1] * b[0]};
  const double det = a[0] * c0[0] + a[1] * c0[1] + a[2] * c0[2];
  if (!std::isfinite(det)) {
    error = "periodic cell determinant overflowed";
    return false;
  }
  if (det < 0.0) {
    error = "periodic lattice must be right-handed with positive determinant";
    return false;
  }
  const double norm_product = norm_a * norm_b * norm_c;
  if (!(det > kMinimumVolumeBohr3) || !std::isfinite(norm_product) ||
      det <= kMinimumDeterminantRatio * norm_product) {
    error = "periodic lattice is singular or nearly degenerate";
    return false;
  }

  const double inv_det = 1.0 / det;
  // L^-1 has columns c0/det, c1/det, c2/det; B = 2*pi*(L^-1)^T has rows 2*pi*c_k/det.
  std::array<double, 9> inv_lat{
      c0[0] * inv_det, c1[0] * inv_det, c2[0] * inv_det, c0[1] * inv_det, c1[1] * inv_det,
      c2[1] * inv_det, c0[2] * inv_det, c1[2] * inv_det, c2[2] * inv_det,
  };
  std::array<double, 9> recip_lat{
      kTwoPi * c0[0] * inv_det, kTwoPi * c0[1] * inv_det, kTwoPi * c0[2] * inv_det,
      kTwoPi * c1[0] * inv_det, kTwoPi * c1[1] * inv_det, kTwoPi * c1[2] * inv_det,
      kTwoPi * c2[0] * inv_det, kTwoPi * c2[1] * inv_det, kTwoPi * c2[2] * inv_det,
  };
  for (std::size_t i = 0; i < 9; ++i) {
    if (!std::isfinite(inv_lat[i]) || !std::isfinite(recip_lat[i])) {
      error = "periodic inverse or reciprocal lattice overflowed";
      return false;
    }
  }

  const std::array<double, 3> recip_norms{
      vec3_norm({recip_lat[0], recip_lat[1], recip_lat[2]}),
      vec3_norm({recip_lat[3], recip_lat[4], recip_lat[5]}),
      vec3_norm({recip_lat[6], recip_lat[7], recip_lat[8]}),
  };
  for (double rn : recip_norms) {
    if (!(rn > 0.0) || !std::isfinite(rn)) {
      error = "periodic reciprocal lattice norm is invalid";
      return false;
    }
  }

  PeriodicCell cell;
  cell.valid_ = true;
  cell.lattice_ = lattice_bohr;
  cell.inverse_lattice_ = inv_lat;
  cell.reciprocal_lattice_ = recip_lat;
  cell.pbc_ = pbc;
  cell.direct_norms_ = {norm_a, norm_b, norm_c};
  cell.reciprocal_norms_ = recip_norms;
  cell.volume_ = det;
  out = cell;
  error.clear();
  return true;
}

std::array<double, 3> PeriodicCell::cartesian_to_fractional(
    const std::array<double, 3>& r) const noexcept {
  return {
      r[0] * inverse_lattice_[0] + r[1] * inverse_lattice_[3] + r[2] * inverse_lattice_[6],
      r[0] * inverse_lattice_[1] + r[1] * inverse_lattice_[4] + r[2] * inverse_lattice_[7],
      r[0] * inverse_lattice_[2] + r[1] * inverse_lattice_[5] + r[2] * inverse_lattice_[8],
  };
}

std::array<double, 3> PeriodicCell::fractional_to_cartesian(
    const std::array<double, 3>& s) const noexcept {
  return {
      s[0] * lattice_[0] + s[1] * lattice_[3] + s[2] * lattice_[6],
      s[0] * lattice_[1] + s[1] * lattice_[4] + s[2] * lattice_[7],
      s[0] * lattice_[2] + s[1] * lattice_[5] + s[2] * lattice_[8],
  };
}

std::array<double, 3> PeriodicCell::minimum_image_fractional_difference(
    const std::array<double, 3>& first, const std::array<double, 3>& second) const noexcept {
  const std::array<double, 3> diff{first[0] - second[0], first[1] - second[1],
                                   first[2] - second[2]};
  const std::array<double, 3> frac = cartesian_to_fractional(diff);
  return {
      frac[0] - std::nearbyint(frac[0]),
      frac[1] - std::nearbyint(frac[1]),
      frac[2] - std::nearbyint(frac[2]),
  };
}

bool PeriodicCell::direct_search_bounds(double cutoff_bohr, double fractional_margin,
                                        std::array<std::int32_t, 3>& bounds,
                                        std::string& error) const {
  if (!valid_) {
    error = "periodic cell is not initialized";
    return false;
  }
  if (!std::isfinite(cutoff_bohr) || cutoff_bohr < 0.0 || !std::isfinite(fractional_margin) ||
      fractional_margin < 0.0) {
    error = "direct lattice search cutoff and margin must be finite and nonnegative";
    return false;
  }
  for (int axis = 0; axis < 3; ++axis) {
    // Cauchy-Schwarz: |s_k| = |r . b_k| / (2*pi) <= cutoff * |b_k| / (2*pi).
    const double raw = cutoff_bohr * (reciprocal_norms_[axis] / kTwoPi) + fractional_margin;
    if (!std::isfinite(raw) || raw > 1.0e6) {
      error = "periodic direct-space search box exceeds safe integer bounds";
      return false;
    }
    bounds[axis] = static_cast<std::int32_t>(std::floor(raw + 1.0e-12));
  }
  std::int64_t box_cells = 0;
  if (!checked_box_volume(bounds, box_cells) || box_cells > kMaxSearchBoxCells) {
    error = "periodic direct-space search box exceeds bounded work limit";
    return false;
  }
  return true;
}

bool PeriodicCell::enumerate_lattice_translations(double cutoff_bohr, std::size_t max_images,
                                                  bool include_zero,
                                                  std::vector<LatticeTranslation>& out,
                                                  std::string& error) const {
  std::array<std::int32_t, 3> bounds{};
  if (!direct_search_bounds(cutoff_bohr, 0.0, bounds, error)) {
    return false;
  }
  const double cutoff_sq = cutoff_bohr * cutoff_bohr;
  std::vector<LatticeTranslation> result;
  for (std::int32_t i = -bounds[0]; i <= bounds[0]; ++i) {
    for (std::int32_t j = -bounds[1]; j <= bounds[1]; ++j) {
      for (std::int32_t k = -bounds[2]; k <= bounds[2]; ++k) {
        if (!include_zero && i == 0 && j == 0 && k == 0) {
          continue;
        }
        const std::array<double, 3> vec = fractional_to_cartesian(
            {static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)});
        const double r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        if (r2 <= cutoff_sq + 1.0e-12) {
          if (result.size() >= max_images) {
            error = "periodic direct-space lattice image count exceeds bounded limit";
            return false;
          }
          result.push_back({{i, j, k}, vec, r2});
        }
      }
    }
  }
  out = std::move(result);
  error.clear();
  return true;
}

bool PeriodicCell::enumerate_reciprocal_vectors(double cutoff_inv_bohr, std::size_t max_vectors,
                                                std::vector<ReciprocalVector>& out,
                                                std::string& error) const {
  if (!valid_) {
    error = "periodic cell is not initialized";
    return false;
  }
  if (!std::isfinite(cutoff_inv_bohr) || cutoff_inv_bohr < 0.0) {
    error = "reciprocal lattice cutoff must be finite and nonnegative";
    return false;
  }
  std::array<std::int32_t, 3> bounds{};
  for (int axis = 0; axis < 3; ++axis) {
    // Dual Cauchy-Schwarz: |m_k| = |G . a_k| / (2*pi) <= cutoff * |a_k| / (2*pi).
    const double raw = cutoff_inv_bohr * (direct_norms_[axis] / kTwoPi);
    if (!std::isfinite(raw) || raw > 1.0e6) {
      error = "periodic reciprocal-space search box exceeds safe integer bounds";
      return false;
    }
    bounds[axis] = static_cast<std::int32_t>(std::floor(raw + 1.0e-12));
  }
  std::int64_t box_cells = 0;
  if (!checked_box_volume(bounds, box_cells) || box_cells > kMaxSearchBoxCells) {
    error = "periodic reciprocal-space search box exceeds bounded work limit";
    return false;
  }

  const double cutoff_sq = cutoff_inv_bohr * cutoff_inv_bohr;
  std::vector<ReciprocalVector> result;
  for (std::int32_t i = -bounds[0]; i <= bounds[0]; ++i) {
    for (std::int32_t j = -bounds[1]; j <= bounds[1]; ++j) {
      for (std::int32_t k = -bounds[2]; k <= bounds[2]; ++k) {
        if (i == 0 && j == 0 && k == 0) {
          continue;
        }
        const double di = static_cast<double>(i);
        const double dj = static_cast<double>(j);
        const double dk = static_cast<double>(k);
        const std::array<double, 3> g{
            di * reciprocal_lattice_[0] + dj * reciprocal_lattice_[3] + dk * reciprocal_lattice_[6],
            di * reciprocal_lattice_[1] + dj * reciprocal_lattice_[4] + dk * reciprocal_lattice_[7],
            di * reciprocal_lattice_[2] + dj * reciprocal_lattice_[5] + dk * reciprocal_lattice_[8],
        };
        const double g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        if (g2 <= cutoff_sq + 1.0e-12) {
          if (result.size() >= max_vectors) {
            error = "periodic reciprocal-space vector count exceeds bounded limit";
            return false;
          }
          result.push_back({{i, j, k}, g, g2});
        }
      }
    }
  }
  out = std::move(result);
  error.clear();
  return true;
}

bool PeriodicCell::wigner_seitz_images(const std::array<double, 3>& first,
                                       const std::array<double, 3>& second, bool exclude_zero,
                                       double tolerance_bohr2, std::vector<WignerSeitzImage>& out,
                                       std::string& error) const {
  if (!valid_) {
    error = "periodic cell is not initialized";
    return false;
  }
  if (!std::isfinite(tolerance_bohr2) || tolerance_bohr2 < 0.0) {
    error = "Wigner-Seitz tolerance must be finite and nonnegative";
    return false;
  }

  // Work in the wrapped minimum-image fractional frame f in [-0.5, 0.5]^3 so
  // unwrapped positions and unimodular basis changes always locate the exact
  // physical Wigner-Seitz nearest images.
  const std::array<double, 3> base_frac = exclude_zero
                                              ? std::array<double, 3>{0.0, 0.0, 0.0}
                                              : minimum_image_fractional_difference(first, second);
  const std::array<double, 3> base_vec = fractional_to_cartesian(base_frac);

  // Upper bound on the shortest image norm from the local {-1, 0, 1}^3 shell.
  double best_r2 = std::numeric_limits<double>::infinity();
  for (int i = -1; i <= 1; ++i) {
    for (int j = -1; j <= 1; ++j) {
      for (int k = -1; k <= 1; ++k) {
        if (exclude_zero && i == 0 && j == 0 && k == 0) {
          continue;
        }
        const std::array<double, 3> t = fractional_to_cartesian(
            {static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)});
        const double dx = base_vec[0] - t[0];
        const double dy = base_vec[1] - t[1];
        const double dz = base_vec[2] - t[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (exclude_zero && r2 < kZeroDistanceSquaredEps) {
          continue;
        }
        if (r2 < best_r2) {
          best_r2 = r2;
        }
      }
    }
  }
  if (!std::isfinite(best_r2)) {
    error = "failed to locate a valid periodic Wigner-Seitz image";
    return false;
  }

  // Exact reciprocal-norm search box covering all vectors that contribute above
  // machine precision to the smooth LogSumExp minimum reference (exp(-40) < eps)
  // and the compact quintic support window [smooth_min_r2, smooth_min_r2 + tol].
  const double search_margin = tolerance_bohr2 > 0.0 ? (2.0 * tolerance_bohr2) : 0.0;
  const double search_cutoff = std::sqrt(best_r2 + search_margin + 1.0e-12);
  std::array<std::int32_t, 3> bounds{};
  if (!direct_search_bounds(search_cutoff, exclude_zero ? 0.0 : 0.5, bounds, error)) {
    return false;
  }

  // First pass finds the true global minimum r^2 (needed for skewed/unimodular cells).
  double min_r2 = best_r2;
  std::vector<WignerSeitzImage> candidates;
  const double upper_r2 = best_r2 + search_margin + 1.0e-12;
  for (std::int32_t i = -bounds[0]; i <= bounds[0]; ++i) {
    for (std::int32_t j = -bounds[1]; j <= bounds[1]; ++j) {
      for (std::int32_t k = -bounds[2]; k <= bounds[2]; ++k) {
        if (exclude_zero && i == 0 && j == 0 && k == 0) {
          continue;
        }
        const std::array<double, 3> t = fractional_to_cartesian(
            {static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)});
        const std::array<double, 3> vec{base_vec[0] - t[0], base_vec[1] - t[1], base_vec[2] - t[2]};
        const double r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        if (exclude_zero && r2 < kZeroDistanceSquaredEps) {
          continue;
        }
        if (r2 <= upper_r2) {
          if (r2 < min_r2) {
            min_r2 = r2;
          }
          candidates.push_back({{i, j, k}, vec, r2, 0.0, {0.0, 0.0, 0.0}, {}});
        }
      }
    }
  }

  // Use a C^infinity LogSumExp smooth minimum reference
  //   ref_r2 = min_r2 - (1 / alpha) * log(sum_j exp(-alpha * (r_j^2 - min_r2)))
  // with alpha = 20 / tolerance_bohr2 when tolerance_bohr2 > 0. Because ref_r2
  // is strictly smooth everywhere (including exact and near-degenerate image
  // ties when farther images lie inside the switching window), both nuclear
  // gradients d(ref_r2)/d(R_first) = 2 * ref_vec_avg and strain derivatives
  // d(ref_r2)/d(eps) = 2 * ref_vv_avg are continuous with no zone-boundary cusp.
  // Beyond 2 * tolerance_bohr2, exp(-40) < DBL_EPSILON so the candidate search
  // cutoff is invisible to IEEE-754 double precision.
  double ref_r2 = min_r2;
  std::array<double, 3> ref_vec_avg{0.0, 0.0, 0.0};
  std::array<double, 9> ref_vv_avg{};
  if (tolerance_bohr2 > 0.0) {
    const double alpha = 20.0 / tolerance_bohr2;
    double lse_sum = 0.0;
    std::array<double, 3> vec_sum{0.0, 0.0, 0.0};
    std::array<double, 9> vv_sum{};
    for (const auto& candidate : candidates) {
      const double diff = candidate.norm_squared - min_r2;
      const double boltz = std::exp(-alpha * diff);
      if (boltz == 0.0) {
        continue;
      }
      lse_sum += boltz;
      vec_sum[0] += boltz * candidate.vector[0];
      vec_sum[1] += boltz * candidate.vector[1];
      vec_sum[2] += boltz * candidate.vector[2];
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          vv_sum[3 * a + b] += boltz * candidate.vector[a] * candidate.vector[b];
        }
      }
    }
    ref_r2 = min_r2 - std::log(lse_sum) / alpha;
    const double inv_lse = 1.0 / lse_sum;
    for (int axis = 0; axis < 3; ++axis) {
      ref_vec_avg[axis] = vec_sum[axis] * inv_lse;
    }
    for (int idx = 0; idx < 9; ++idx) {
      ref_vv_avg[idx] = vv_sum[idx] * inv_lse;
    }
  } else {
    std::size_t min_vec_count = 0u;
    for (const auto& candidate : candidates) {
      if (candidate.norm_squared == min_r2) {
        ref_vec_avg[0] += candidate.vector[0];
        ref_vec_avg[1] += candidate.vector[1];
        ref_vec_avg[2] += candidate.vector[2];
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            ref_vv_avg[3 * a + b] += candidate.vector[a] * candidate.vector[b];
          }
        }
        ++min_vec_count;
      }
    }
    const double inv_min_count =
        min_vec_count > 0u ? (1.0 / static_cast<double>(min_vec_count)) : 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      ref_vec_avg[axis] *= inv_min_count;
    }
    for (int idx = 0; idx < 9; ++idx) {
      ref_vv_avg[idx] *= inv_min_count;
    }
  }

  std::vector<WignerSeitzImage> selected;
  double weight_sum = 0.0;
  std::array<double, 3> weight_grad_sum{0.0, 0.0, 0.0};
  std::array<double, 9> weight_strain_sum{};
  for (const auto& candidate : candidates) {
    const double delta = std::max(0.0, candidate.norm_squared - ref_r2);
    if (delta <= tolerance_bohr2) {
      const double w = smooth_quintic_weight(delta, tolerance_bohr2);
      if (w > 0.0) {
        WignerSeitzImage img = candidate;
        img.weight = w;
        const double dw_ddelta = smooth_quintic_weight_derivative(delta, tolerance_bohr2);
        if (dw_ddelta != 0.0) {
          for (int axis = 0; axis < 3; ++axis) {
            const double gw = dw_ddelta * 2.0 * (img.vector[axis] - ref_vec_avg[axis]);
            img.weight_gradient[axis] = gw;
            weight_grad_sum[axis] += gw;
          }
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              const int idx = 3 * a + b;
              const double sw = dw_ddelta * 2.0 * (img.vector[a] * img.vector[b] - ref_vv_avg[idx]);
              img.weight_strain[idx] = sw;
              weight_strain_sum[idx] += sw;
            }
          }
        }
        selected.push_back(img);
        weight_sum += w;
      }
    }
  }
  if (selected.empty() || !(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
    error = "Wigner-Seitz image selection produced empty or nonfinite weights";
    return false;
  }
  const double inv_weight_sum = 1.0 / weight_sum;
  for (auto& img : selected) {
    const double norm_w = img.weight * inv_weight_sum;
    for (int axis = 0; axis < 3; ++axis) {
      img.weight_gradient[axis] =
          (img.weight_gradient[axis] - norm_w * weight_grad_sum[axis]) * inv_weight_sum;
    }
    for (int idx = 0; idx < 9; ++idx) {
      img.weight_strain[idx] =
          (img.weight_strain[idx] - norm_w * weight_strain_sum[idx]) * inv_weight_sum;
    }
    img.weight = norm_w;
  }
  std::sort(selected.begin(), selected.end(),
            [](const WignerSeitzImage& a, const WignerSeitzImage& b) {
              if (a.norm_squared != b.norm_squared) {
                return a.norm_squared < b.norm_squared;
              }
              return a.shift < b.shift;
            });

  out = std::move(selected);
  error.clear();
  return true;
}

}  // namespace generativeqc::core
