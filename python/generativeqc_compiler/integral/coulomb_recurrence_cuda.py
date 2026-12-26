"""Compiler-owned CUDA lowering for the shared Cartesian Coulomb recurrence."""

from __future__ import annotations


def emit_high_order_coulomb_support() -> str:
    """Emit scalar and preweighted order-5..7 Cartesian Coulomb consumers."""

    return r"""/**
 * Compiler-owned primitive-local powers for the bounded high-order Coulomb
 * recurrence. Keep the workspace shape and arithmetic order stable: this is
 * an ownership migration of the qualified native implementation.
 */
template <unsigned MaximumOrder>
struct HighOrderCoulombWorkspace {
  static_assert(MaximumOrder >= 5 && MaximumOrder <= 7);
  Vec3<double> difference;
  double coordinate_powers[3][MaximumOrder + 1];
  double negative_two_rho_powers[MaximumOrder + 1];
};

template <unsigned MaximumOrder>
__device__ inline HighOrderCoulombWorkspace<MaximumOrder>
make_high_order_coulomb_workspace(
    double rho, const Vec3<double>& difference) {
  HighOrderCoulombWorkspace<MaximumOrder> workspace{};
  workspace.difference = difference;
  const double coords[3] = {difference.x, difference.y, difference.z};
#pragma unroll
  for (unsigned axis = 0U; axis < 3U; ++axis) {
    const double delta = coords[axis];
    double acc = 1.0;
    workspace.coordinate_powers[axis][0] = acc;
#pragma unroll
    for (unsigned power = 1U; power <= MaximumOrder; ++power) {
      acc *= delta;
      workspace.coordinate_powers[axis][power] = acc;
    }
  }
  const double neg_two_rho = -2.0 * rho;
  double rho_acc = 1.0;
  workspace.negative_two_rho_powers[0] = rho_acc;
#pragma unroll
  for (unsigned power = 1U; power <= MaximumOrder; ++power) {
    rho_acc *= neg_two_rho;
    workspace.negative_two_rho_powers[power] = rho_acc;
  }
  return workspace;
}

/** Number of ways to form `pairs` disjoint contractions from one axis. */
__device__ inline unsigned axis_wick_multiplicity(
    unsigned order, unsigned pairs) {
  if (pairs == 0U) return 1U;
  if (pairs == 1U) return (order * (order - 1U)) >> 1U;
  if (pairs == 2U) {
    return (order * (order - 1U) * (order - 2U) * (order - 3U)) >> 3U;
  }
  if (pairs == 3U && order <= 7U) {
    return order < 6U ? 0U : (order == 6U ? 15U : 105U);
  }
  return order * (order - 1U) * (order - 2U) * (order - 3U) *
         (order - 4U) * (order - 5U) / 48U;
}

/** Evaluate one Cartesian Coulomb derivative through `MaximumOrder`.
 * PreweightedBoys borrows (-2*rho)^n F_n prepared once for an entire spatial
 * box. Its low-degree states also use the cached coordinate/rho powers rather
 * than independently rebuilding the closed order-zero-through-four factors.
 * The default specialization retains its original arithmetic and ABI. */
template <unsigned MaximumOrder, bool PreweightedBoys = false>
__device__ inline double high_order_coulomb(
    unsigned derivative_state, double rho,
    const HighOrderCoulombWorkspace<MaximumOrder>& workspace,
    const double* __restrict__ boys) {
  const unsigned x_order = derivative_state & 7U;
  const unsigned y_order = (derivative_state >> 3U) & 7U;
  const unsigned z_order = (derivative_state >> 6U) & 7U;
  const unsigned total_order = x_order + y_order + z_order;
  if constexpr (!PreweightedBoys) {
    if (total_order < 5U) {
      return fourth_order_coulomb(
          derivative_state, rho, workspace.difference, boys);
    }
  }

  const unsigned x_max = x_order >> 1U;
  const unsigned y_max = y_order >> 1U;
  const unsigned z_max = z_order >> 1U;
  double value = 0.0;
  for (unsigned x_pairs = 0U; x_pairs <= x_max; ++x_pairs) {
    const double x_factor =
        static_cast<double>(axis_wick_multiplicity(x_order, x_pairs)) *
        workspace.coordinate_powers[0][x_order - 2U * x_pairs];
    const unsigned order_x = total_order - x_pairs;
    for (unsigned y_pairs = 0U; y_pairs <= y_max; ++y_pairs) {
      const double xy_factor =
          x_factor *
          static_cast<double>(axis_wick_multiplicity(y_order, y_pairs)) *
          workspace.coordinate_powers[1][y_order - 2U * y_pairs];
      const unsigned order_xy = order_x - y_pairs;
      for (unsigned z_pairs = 0U; z_pairs <= z_max; ++z_pairs) {
        const unsigned boys_order = order_xy - z_pairs;
        const double z_factor =
            static_cast<double>(axis_wick_multiplicity(z_order, z_pairs)) *
            workspace.coordinate_powers[2][z_order - 2U * z_pairs];
        if constexpr (PreweightedBoys) {
          value += (xy_factor * z_factor) * boys[boys_order];
        } else {
          value += (xy_factor * z_factor) *
                   (workspace.negative_two_rho_powers[boys_order] *
                    boys[boys_order]);
        }
      }
    }
  }
  return value;
}
"""
