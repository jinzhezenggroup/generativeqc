#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "generativeqc/periodic_response.h"

extern "C" {

generativeqc_status generativeqc_calculation_periodic_cpks_hvp_v1(
    const generativeqc_calculation* calculation, const double* direction, size_t direction_len,
    double tolerance, uint32_t max_iterations, double* hvp_out, uint32_t* iterations_out,
    double* residual_out) {
  if (!calculation || !direction || !hvp_out || !(tolerance > 0.0) || !std::isfinite(tolerance) ||
      max_iterations == 0u) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const std::size_t expected_len = 3u * calculation->plan->atom_count();
    if (expected_len == 0u || direction_len != expected_len) {
      calculation->context->last_detail =
          "periodic CPKS HVP direction_len must equal 3 * atom_count";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    std::vector<double> dir(direction, direction + direction_len);
    for (double v : dir) {
      if (!std::isfinite(v)) {
        calculation->context->last_detail = "periodic CPKS HVP direction contains non-finite value";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
    }
    const auto eval = calculation->plan->evaluate_periodic_cpks_hvp(dir, tolerance, max_iterations);
    if (eval.hvp.size() != expected_len) {
      calculation->context->last_detail = "periodic CPKS HVP returned unexpected output length";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    std::copy(eval.hvp.begin(), eval.hvp.end(), hvp_out);
    if (iterations_out) *iterations_out = static_cast<uint32_t>(eval.iterations);
    if (residual_out) *residual_out = eval.residual;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

generativeqc_status generativeqc_calculation_periodic_dfpt_qpoint_v1(
    const generativeqc_calculation* calculation, const double* q_fractional, double tolerance,
    uint32_t max_iterations, double* fc_re_out, double* fc_im_out, uint32_t* iterations_out,
    double* residual_out, double* raw_symmetry_error_out) {
  if (!calculation || !q_fractional || !fc_re_out || !fc_im_out || !(tolerance > 0.0) ||
      !std::isfinite(tolerance) || max_iterations == 0u) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(q_fractional[i])) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const std::size_t nat = calculation->plan->atom_count();
    const std::size_t nmodes = 3u * nat;
    if (nmodes == 0u) {
      calculation->context->last_detail = "periodic q-point DFPT requires at least one atom";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const std::array<double, 3> q_frac{q_fractional[0], q_fractional[1], q_fractional[2]};
    const auto eval =
        calculation->plan->evaluate_periodic_dfpt_qpoint(q_frac, tolerance, max_iterations);
    if (eval.fc_re.size() != nmodes * nmodes || eval.fc_im.size() != nmodes * nmodes) {
      calculation->context->last_detail =
          "periodic q-point DFPT returned unexpected force-constant matrix dimensions";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    std::copy(eval.fc_re.begin(), eval.fc_re.end(), fc_re_out);
    std::copy(eval.fc_im.begin(), eval.fc_im.end(), fc_im_out);
    if (iterations_out) *iterations_out = static_cast<uint32_t>(eval.total_iterations);
    if (residual_out) *residual_out = eval.max_residual;
    if (raw_symmetry_error_out) *raw_symmetry_error_out = eval.raw_symmetry_error;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

}  // extern "C"
