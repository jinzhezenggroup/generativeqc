#pragma once

#include <cstddef>

namespace generativeqc::scf::solver {

/** Bounded, per-solve detector for repeated near-frontier Aufbau jumps. The
 * scales below select an iteration proposal; they are not acceptance gates.
 * Exact numerical ties remain with the stationary-cycle gauge policy. */
class OpenShellRootFollowing {
 public:
  bool active() const noexcept { return active_; }

  /** Return true only when the caller should discard its incompatible Aufbau
   * history and retry from the current determinant, not the jumping proposal. */
  bool observe(unsigned iteration, bool seeded, bool stationary, double gap, double density_change,
               double residual) noexcept {
    if (active_ || !(gap > 1e-9 && gap < 0.025) ||
        !(density_change > 0.005 && density_change > 8 * residual))
      return false;
    if ((seeded && stationary) || (iteration >= 6 && ++jumps_ == 2)) {
      active_ = true;
      return true;
    }
    return false;
  }

 private:
  unsigned jumps_{};
  bool active_{};
};

/** Occupation fit is c^T S D_previous S c for a unit-occupation spin.
 * Keep eigensolver energy order for an exactly equal fit. */
#ifdef __CUDACC__
__host__ __device__
#endif
    inline bool better_occupation_fit(double left, std::size_t left_index, double right,
                                      std::size_t right_index) noexcept {
  // A total ordering keeps the device permutation bijective even before
  // the ordinary finite-matrix diagnostics reject malformed input.
  const bool left_nan = left != left, right_nan = right != right;
  if (left_nan || right_nan) return left_nan == right_nan ? left_index < right_index : right_nan;
  return left > right || (left == right && left_index < right_index);
}

}  // namespace generativeqc::scf::solver
