"""Compiler-owned fused relative-pair contraction for exact Direct forces."""


def emit_direct_relative_response_support() -> str:
    """Emit bounded pair preparation and a fused nuclear-response contraction.

    Runtime consumers own screening, weights, unique-atom projection and scatter.
    This reusable schedule lends scalar spatial roots and relative Hermite
    responses to every independent atom without recomputing their contractions.
    """
    return _RELATIVE_SUPPORT


_RELATIVE_SUPPORT = r"""
struct DirectRelativePairDerivativeRecurrence {
  using Pair = ShellPairHermiteCoefficients<Dual, 2, 2>;
  Pair bra[3], ket[3];
  CoulombAuxiliary<double, 9> coulomb;
  Vec3<double> first_product;
  double p, q, primitive_prefactor, coefficients[4], product_scales[4], response_scales[3][3];
};
static_assert(sizeof(DirectRelativePairDerivativeRecurrence) <= (12U << 10));
/** Seed one relative pair displacement, independently of atom identity.
 * Repeated atom identities are projected only after the shared contraction.
 * Gaussian decay stays inside the existing Hermite recurrence; no Gaussian
 * factor is divided out, including at underflow and coincident centers. */
__device__ inline void prepare_direct_relative_pair(
    const PrimitivePairData& cached, double alpha, double beta,
    const Vec3<double>& first, const Vec3<double>& second,
    DirectRelativePairDerivativeRecurrence::Pair* coefficients,
    unsigned first_angular, unsigned second_angular, unsigned axis) {
  const Dual first_axis{vec_axis(first, axis), 1.0};
  const Dual second_axis{vec_axis(second, axis), 0.0};
  const Dual product_axis{vec_axis(cached.product_center, axis), alpha / (alpha + beta)};
  const Dual difference = first_axis - second_axis;
  fill_shell_pair_hermite_geometry<2, 2>(first_angular, second_angular, product_axis,
      first_axis, second_axis, cached.exponent_sum,
      qexp(-cached.reduced_exponent * difference * difference), coefficients[axis]);
}

/** Contract a relative-response basis once, rather than once per atom.
 * Each axis convolution shares its primal coefficient with both pair responses.
 * Only nine response sums survive the contraction: bra, ket and P-Q for xyz.
 * Nuclear Jacobians are constant during this sum and are applied by the caller.
 * The packed axis rows require at most eleven triples, never an AO tensor. */
__device__ inline void contract_direct_relative_response_basis(
    const Angular& first, const Angular& second, const Angular& third, const Angular& fourth,
    const DirectRelativePairDerivativeRecurrence& recurrence,
    double (&responses)[3][3]) {
  struct Weight { double value, bra, ket; };
  Weight weights[11];
  unsigned degrees[3], offsets[3], offset = 0U;
  for (unsigned axis = 0; axis < 3U; ++axis) {
    const unsigned first_degree = angular_axis(first, axis);
    const unsigned second_degree = angular_axis(second, axis);
    const unsigned third_degree = angular_axis(third, axis);
    const unsigned fourth_degree = angular_axis(fourth, axis);
    degrees[axis] = first_degree + second_degree + third_degree + fourth_degree;
    offsets[axis] = offset;
    offset += degrees[axis] + 1U;
    auto* row = weights + offsets[axis];
    for (unsigned state = 0; state <= degrees[axis]; ++state) row[state] = {};
    for (unsigned bra = 0; bra <= first_degree + second_degree; ++bra) {
      const auto left = recurrence.bra[axis].at(first_degree, second_degree, bra);
      for (unsigned ket = 0; ket <= third_degree + fourth_degree; ++ket) {
        const auto right = recurrence.ket[axis].at(third_degree, fourth_degree, ket);
        const double rv = (ket & 1U) ? -right.value : right.value;
        const double rd = (ket & 1U) ? -right.derivative : right.derivative;
        auto& item = row[bra + ket];
        item.value += left.value * rv;
        item.bra += left.derivative * rv;
        item.ket += left.value * rd;
      }
    }
  }
  // Hoist x and (x, y) axis products out of the innermost z loop so each
  // (axis_x, axis_y, axis_z) point executes straight-line FMAs with zero
  // inner-axis branches or redundant products.
  for (unsigned axis_x = 0; axis_x <= degrees[0]; ++axis_x) {
    const Weight wx = weights[axis_x];
    for (unsigned axis_y = 0; axis_y <= degrees[1]; ++axis_y) {
      const Weight wy = weights[offsets[1] + axis_y];
      const double xy_val = wx.value * wy.value;
      const double xy_bra_x = wx.bra * wy.value;
      const double xy_ket_x = wx.ket * wy.value;
      const double xy_bra_y = wy.bra * wx.value;
      const double xy_ket_y = wy.ket * wx.value;
      for (unsigned axis_z = 0; axis_z <= degrees[2]; ++axis_z) {
        const Weight wz = weights[offsets[2] + axis_z];
        const double coulomb = recurrence.coulomb.at(0, axis_x, axis_y, axis_z);
        const double z_coulomb = wz.value * coulomb;
        const double coefficient = xy_val * wz.value;
        responses[0][0] += xy_bra_x * z_coulomb;
        responses[1][0] += xy_ket_x * z_coulomb;
        responses[0][1] += xy_bra_y * z_coulomb;
        responses[1][1] += xy_ket_y * z_coulomb;
        responses[0][2] += (xy_val * wz.bra) * coulomb;
        responses[1][2] += (xy_val * wz.ket) * coulomb;
        responses[2][0] += coefficient * recurrence.coulomb.at(0, axis_x + 1U, axis_y, axis_z);
        responses[2][1] += coefficient * recurrence.coulomb.at(0, axis_x, axis_y + 1U, axis_z);
        responses[2][2] += coefficient * recurrence.coulomb.at(0, axis_x, axis_y, axis_z + 1U);
      }
    }
  }
}

"""
