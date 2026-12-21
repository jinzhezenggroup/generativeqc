#ifndef GENERATIVEQC_CORE_PERIODIC_CELL_HPP
#define GENERATIVEQC_CORE_PERIODIC_CELL_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace generativeqc::core {

/// Default upper bound on enumerated direct or reciprocal lattice vectors to
/// fail closed before pathological or nearly singular cells exhaust memory.
inline constexpr std::size_t kDefaultMaxLatticeImages = 250000u;

/// Default squared-distance switching interval (Bohr^2) for smooth Wigner-Seitz
/// nearest-image averaging across zone boundaries.
inline constexpr double kDefaultWignerSeitzToleranceBohr2 = 0.3;

/// One lattice translation vector with its integer cell indices and Cartesian
/// displacement T = n[0]*a + n[1]*b + n[2]*c in Bohr.
struct LatticeTranslation {
  std::array<std::int32_t, 3> shift{};
  std::array<double, 3> vector{};
  double norm_squared = 0.0;
};

/// One reciprocal lattice vector G = m[0]*b0 + m[1]*b1 + m[2]*b2 in Bohr^-1.
struct ReciprocalVector {
  std::array<std::int32_t, 3> index{};
  std::array<double, 3> vector{};
  double norm_squared = 0.0;
};

/// Smoothly weighted Wigner-Seitz nearest image for a periodic atom pair.
struct WignerSeitzImage {
  std::array<std::int32_t, 3> shift{};
  /// Cartesian image displacement vector (base_vec - T) in Bohr.
  std::array<double, 3> vector{};
  double norm_squared = 0.0;
  /// Normalized C^2 switching weight; weights across a pair sum to 1.0.
  double weight = 0.0;
  /// Analytical gradient d(weight)/d(R_first) = -d(weight)/d(R_second) in Bohr^-1.
  /// Sums to zero across the selected image set.
  std::array<double, 3> weight_gradient{};
  /// Analytical homogeneous strain derivative d(weight)/d(eps_{alpha,beta})
  /// (row-major symmetric 3x3, dimensionless). Sums to zero across images.
  std::array<double, 9> weight_strain{};
};

/**
 * Backend-neutral 3-D periodic simulation cell in atomic units (Bohr).
 *
 * The direct lattice matrix L is stored row-major with rows a, b, c so that a
 * fractional row vector s maps to Cartesian coordinates r = s * L:
 *   r[j] = s[0]*L[0,j] + s[1]*L[1,j] + s[2]*L[2,j].
 *
 * Reciprocal lattice rows satisfy L * B^T = 2*pi * I_3. This contract mirrors
 * `generativeqc_compiler.periodic.PeriodicCell` and is shared across periodic
 * electronic-structure methods without depending on any method internals.
 */
class PeriodicCell {
 public:
  PeriodicCell() noexcept = default;

  /// Validate and construct a right-handed 3-D periodic cell from row-major
  /// direct lattice vectors in Bohr.
  static bool create(const std::array<double, 9>& lattice_bohr, const std::array<bool, 3>& pbc,
                     PeriodicCell& out, std::string& error);

  [[nodiscard]] bool valid() const noexcept { return valid_; }
  [[nodiscard]] const std::array<double, 9>& lattice() const noexcept { return lattice_; }
  [[nodiscard]] const std::array<double, 9>& inverse_lattice() const noexcept {
    return inverse_lattice_;
  }
  [[nodiscard]] const std::array<double, 9>& reciprocal_lattice() const noexcept {
    return reciprocal_lattice_;
  }
  [[nodiscard]] const std::array<bool, 3>& pbc() const noexcept { return pbc_; }
  [[nodiscard]] double volume() const noexcept { return volume_; }
  [[nodiscard]] const std::array<double, 3>& direct_norms() const noexcept { return direct_norms_; }
  [[nodiscard]] const std::array<double, 3>& reciprocal_norms() const noexcept {
    return reciprocal_norms_;
  }

  /// Convert a Cartesian vector in Bohr to fractional cell coordinates s = r * L^-1.
  [[nodiscard]] std::array<double, 3> cartesian_to_fractional(
      const std::array<double, 3>& r) const noexcept;

  /// Convert fractional cell coordinates to Cartesian coordinates r = s * L in Bohr.
  [[nodiscard]] std::array<double, 3> fractional_to_cartesian(
      const std::array<double, 3>& s) const noexcept;

  /// Compute the minimum-image fractional difference in [-0.5, 0.5]^3 for two
  /// arbitrary unwrapped Cartesian positions (R_first - R_second).
  [[nodiscard]] std::array<double, 3> minimum_image_fractional_difference(
      const std::array<double, 3>& first, const std::array<double, 3>& second) const noexcept;

  /// Compute the integer search bounds along (a, b, c) guaranteed to cover all
  /// translations satisfying |(f + n) * L| <= cutoff for any |f_k| <= fractional_margin.
  bool direct_search_bounds(double cutoff_bohr, double fractional_margin,
                            std::array<std::int32_t, 3>& bounds, std::string& error) const;

  /// Enumerate all lattice translations T = n * L with |T| <= cutoff_bohr in
  /// deterministic lexicographic order.
  bool enumerate_lattice_translations(double cutoff_bohr, std::size_t max_images, bool include_zero,
                                      std::vector<LatticeTranslation>& out,
                                      std::string& error) const;

  /// Enumerate all nonzero reciprocal lattice vectors G = m * B with
  /// |G| <= cutoff_inv_bohr in deterministic lexicographic order.
  bool enumerate_reciprocal_vectors(double cutoff_inv_bohr, std::size_t max_vectors,
                                    std::vector<ReciprocalVector>& out, std::string& error) const;

  /// Compute the smoothly weighted Wigner-Seitz nearest-image set for a pair
  /// displacement between unwrapped positions R_first and R_second.
  ///
  /// When `exclude_zero` is true (same-atom pairs), the zero displacement is
  /// excluded and the nearest nonzero periodic self-images are returned.
  bool wigner_seitz_images(const std::array<double, 3>& first, const std::array<double, 3>& second,
                           bool exclude_zero, double tolerance_bohr2,
                           std::vector<WignerSeitzImage>& out, std::string& error) const;

 private:
  bool valid_ = false;
  std::array<double, 9> lattice_{};
  std::array<double, 9> inverse_lattice_{};
  std::array<double, 9> reciprocal_lattice_{};
  std::array<bool, 3> pbc_{false, false, false};
  std::array<double, 3> direct_norms_{};
  std::array<double, 3> reciprocal_norms_{};
  double volume_ = 0.0;
};

}  // namespace generativeqc::core

#endif  // GENERATIVEQC_CORE_PERIODIC_CELL_HPP
