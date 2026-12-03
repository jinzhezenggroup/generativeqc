"""Bounded mixed-geometry lowering of host s/p/d/f S/T/V 4-field jets.

Emits ``host_ks_response/one_electron_mixed.cpp`` from the backend-neutral
Recurrence IR in ``one_electron_mixed_recurrence.py`` via ``recurrence_cpp.py``,
replacing ~300,000 lines (13.4 MB) of symbolically unrolled per-component DAGs
with compact 4-field mixed Jet Obara--Saika and McMurchie--Davidson recurrences.
"""

from __future__ import annotations

from .one_electron_mixed_recurrence import build_one_electron_mixed_recurrence_module
from .recurrence_cpp import emit_recurrence_module_cpp


def emit_one_electron_mixed_cpu() -> str:
    """Emit finite unnormalized Cartesian s/p/d/f S/T and unit-charge V jets.

    Public coefficients/normalization and method weights remain the native
    consumer's responsibility. The common-origin input frame makes rigid
    translation exact. Only four mixed scalar fields per operator are retained;
    no coordinate Hessian, runtime compilation or runtime reference is used.
    """
    module = build_one_electron_mixed_recurrence_module(max_angular=3)
    ir_body = emit_recurrence_module_cpp(module, device_qualifier="inline")
    # Insert range_moments-backed boys_values_order inside namespace detail
    # before fill_coulomb_r0 so the proven in-place Coulomb pass reuses the
    # exact native range_moments Boys evaluator.
    boys_bridge = (
        "namespace detail {\n"
        "inline void boys_values_order(unsigned order, double argument, double* out) {\n"
        "  if (!range_moments(order, argument, 1, CoulombRange::Full, 0, out)) {\n"
        "    for (unsigned i = 0U; i <= order; ++i) out[i] = NAN;\n"
        "  }\n"
        "}"
    )
    ir_body = ir_body.replace("namespace detail {", boys_bridge, 1)

    entry_wrappers = r"""
namespace {

inline bool validate_powers(const unsigned* powers) noexcept {
  for (unsigned i = 0U; i < 6U; ++i) {
    if (powers[i] > 3U) return false;
  }
  return (powers[0] + powers[1] + powers[2] <= 3U) &&
         (powers[3] + powers[4] + powers[5] <= 3U);
}

inline bool shift_frame(unsigned count, const double* centers,
                        const double* left, const double* right,
                        double* coordinates, double* moving_left,
                        double* moving_right) noexcept {
  const unsigned fields = 3U * count;
  const unsigned origin_base = 3U * (count - 1U);
  for (unsigned field = 0U; field < fields; ++field) {
    const unsigned origin = origin_base + (field % 3U);
    coordinates[field] = centers[field] - centers[origin];
    moving_left[field] = left[field] - left[origin];
    moving_right[field] = right[field] - right[origin];
    if (!std::isfinite(centers[field]) || !std::isfinite(left[field]) ||
        !std::isfinite(right[field]) || !std::isfinite(coordinates[field]) ||
        !std::isfinite(moving_left[field]) || !std::isfinite(moving_right[field])) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool overlap_kinetic(const double* exponents, const double* centers,
                     const unsigned* powers, const double* left,
                     const double* right, double* output) noexcept {
  if (!exponents || !centers || !powers || !left || !right || !output) return false;
  const double alpha = exponents[0], beta = exponents[1];
  if (!(alpha > 0.0) || !(beta > 0.0) || !std::isfinite(alpha + beta)) return false;
  if (!validate_powers(powers)) return false;
  double coordinates[6], moving_left[6], moving_right[6];
  if (!shift_frame(2U, centers, left, right, coordinates, moving_left, moving_right)) {
    return false;
  }
  std::array<double, 8> candidate{};
  detail::eval_overlap_kinetic_mixed(alpha, beta, powers, coordinates,
                                     moving_left, moving_right, candidate.data());
  for (double value : candidate) {
    if (!std::isfinite(value)) return false;
  }
  std::copy(candidate.begin(), candidate.end(), output);
  return true;
}

bool attraction(const double* exponents, const double* centers,
                const unsigned* powers, const double* left,
                const double* right, double* output) noexcept {
  if (!exponents || !centers || !powers || !left || !right || !output) return false;
  const double alpha = exponents[0], beta = exponents[1];
  if (!(alpha > 0.0) || !(beta > 0.0) || !std::isfinite(alpha + beta)) return false;
  if (!validate_powers(powers)) return false;
  double coordinates[9], moving_left[9], moving_right[9];
  if (!shift_frame(3U, centers, left, right, coordinates, moving_left, moving_right)) {
    return false;
  }
  double ab[3], left_ab[3], right_ab[3];
  for (unsigned axis = 0U; axis < 3U; ++axis) {
    ab[axis] = centers[axis] - centers[3U + axis];
    left_ab[axis] = left[axis] - left[3U + axis];
    right_ab[axis] = right[axis] - right[3U + axis];
    if (!std::isfinite(ab[axis]) || !std::isfinite(left_ab[axis]) ||
        !std::isfinite(right_ab[axis])) {
      return false;
    }
  }
  std::array<double, 4> candidate{};
  detail::eval_attraction_mixed(alpha, beta, powers, coordinates,
                                moving_left, moving_right, ab, left_ab,
                                right_ab, candidate.data());
  for (double value : candidate) {
    if (!std::isfinite(value)) return false;
  }
  std::copy(candidate.begin(), candidate.end(), output);
  return true;
}
"""
    return (
        '#include "integrals/host_mixed_primitives.hpp"\n'
        '#include "integrals/range_moments.hpp"\n'
        "#include <algorithm>\n"
        "#include <array>\n"
        "#include <cmath>\n"
        "namespace generativeqc::integrals::host_mixed {\n"
        f"{ir_body}\n"
        f"{entry_wrappers}\n"
        "}  // namespace generativeqc::integrals::host_mixed\n"
    )
