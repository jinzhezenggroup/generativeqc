#include <algorithm>

#include "methods/batch_capabilities.hpp"
#include "methods/method.hpp"

namespace generativeqc::methods {
namespace {
runtime::CompiledExecutionBinding owner_binding(const void* owner, generativeqc_backend backend,
                                                int device) {
  // The retained method owns immutable scientific controls. Its exact source
  // comparisons and #929 generations remain authoritative; this binding only
  // prevents crossing an owner/target lifetime and is not an artifact cache key.
  return {"native-owned-method-plan", device, nullptr, owner, nullptr, static_cast<int>(backend)};
}
}  // namespace

PreparedCalculation::PreparedCalculation(generativeqc_backend backend, int device) {
  lifecycle_.bind(owner_binding(this, backend, device));
}

Result PreparedCalculation::execute(bool compute_forces, unsigned components) {
  if (lifecycle_.failed()) reset_execution();
  lifecycle_.begin();
  try {
    invalidate_result();
    auto result = execute_components_impl(compute_forces, components);
    if (result.convergence.converged) {
      lifecycle_.mark_success();
    } else {
      lifecycle_.mark_failure("endpoint did not converge");
    }
    return result;
  } catch (...) {
    lifecycle_.abort();
    try {
      invalidate_result();
    } catch (...) {
      // Cleanup cannot replace the numerical/driver/allocation exception.
    }
    throw;
  }
}

Result PreparedCalculation::execute_periodic(bool compute_forces, bool compute_stress) {
  if (!compute_stress) return execute(compute_forces, 0);
  if (lifecycle_.failed()) reset_execution();
  lifecycle_.begin();
  try {
    invalidate_result();
    auto result = execute_periodic_impl(compute_forces, compute_stress);
    if (result.convergence.converged) {
      lifecycle_.mark_success();
    } else {
      lifecycle_.mark_failure("endpoint did not converge");
    }
    return result;
  } catch (...) {
    lifecycle_.abort();
    try {
      invalidate_result();
    } catch (...) {
      // Cleanup cannot replace the numerical/driver/allocation exception.
    }
    throw;
  }
}

Result PreparedCalculation::execute_periodic_impl(bool compute_forces, bool compute_stress) {
  if (compute_stress) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "method does not support periodic stress");
  }
  return execute_impl(compute_forces);
}

PeriodicCpksHvpEvaluation PreparedCalculation::evaluate_periodic_cpks_hvp(
    const std::vector<double>& direction, double tolerance, unsigned max_iterations) const {
  (void)direction;
  (void)tolerance;
  (void)max_iterations;
  throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                    "prepared calculation does not support periodic CPKS HVP");
}

PeriodicDfptQPointEvaluation PreparedCalculation::evaluate_periodic_dfpt_qpoint(
    const std::array<double, 3>& q_fractional, double tolerance, unsigned max_iterations) const {
  (void)q_fractional;
  (void)tolerance;
  (void)max_iterations;
  throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                    "prepared calculation does not support periodic q-point DFPT");
}

void PreparedCalculation::reset_execution() {
  if (lifecycle_.running() || lifecycle_.closed())
    throw std::logic_error("cannot reset a running or closed prepared calculation");
  invalidate_result();
  reset_execution_impl();
  if (lifecycle_.failed())
    lifecycle_.recover();
  else {
    auto binding = lifecycle_.binding();
    lifecycle_.invalidate();
    lifecycle_.bind(std::move(binding));
  }
}

void PreparedCalculation::close_execution() {
  if (lifecycle_.closed()) return;
  if (lifecycle_.running()) throw std::logic_error("cannot close a running prepared calculation");
  invalidate_result();
  lifecycle_.close();
}

void PreparedCalculation::reject_execution() noexcept {
  if (lifecycle_.running() || lifecycle_.closed()) return;
  if (!lifecycle_.failed()) lifecycle_.abort();
  try {
    invalidate_result();
  } catch (...) {
  }
}

PreparedBatch::PreparedBatch(generativeqc_backend backend, int device) {
  lifecycle_.bind(owner_binding(this, backend, device));
}

std::vector<BatchItemResult> PreparedBatch::execute(const Coordinates& coordinates,
                                                    bool compute_forces) {
  return execute_request(coordinates, compute_forces, std::nullopt, false);
}

std::vector<BatchItemResult> PreparedBatch::execute_periodic(const Coordinates& coordinates,
                                                             bool compute_forces,
                                                             bool compute_stress) {
  return execute_request(coordinates, compute_forces, std::nullopt, compute_stress);
}

std::vector<BatchItemResult> PreparedBatch::execute_selected_forces(
    const Coordinates& coordinates, std::span<const std::uint8_t> forces) {
  return execute_request(coordinates, false, forces, false);
}

std::vector<BatchItemResult> PreparedBatch::execute_periodic_impl(const Coordinates& coordinates,
                                                                  bool compute_forces,
                                                                  bool compute_stress) {
  if (compute_stress) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "prepared batch does not support periodic stress");
  }
  return execute_impl(coordinates, compute_forces);
}

std::vector<BatchItemResult> PreparedBatch::execute_selected_forces_impl(
    const Coordinates&, std::span<const std::uint8_t>) {
  throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                    "prepared batch does not support per-item force selection");
}

std::vector<BatchItemResult> PreparedBatch::execute_request(
    const Coordinates& coordinates, bool compute_forces,
    std::optional<std::span<const std::uint8_t>> selected_forces, bool compute_stress) {
  if (lifecycle_.failed()) reset_execution();
  lifecycle_.begin();
  try {
    invalidate_result();
    if (selected_forces && (selected_forces->size() != size() ||
                            std::any_of(selected_forces->begin(), selected_forces->end(),
                                        [](auto value) { return value > 1; })))
      throw std::invalid_argument("force selection must contain one boolean per batch item");
    auto results = selected_forces
                       ? execute_selected_forces_impl(coordinates, *selected_forces)
                       : (compute_stress ? execute_periodic_impl(coordinates, compute_forces, true)
                                         : execute_impl(coordinates, compute_forces));
    if (results.size() != size())
      throw std::logic_error("prepared batch returned an incomplete result fleet");
    // A completed ragged dispatch is not a claim that every item succeeded.
    // Item status, publication generations and last-good seeds stay native.
    lifecycle_.mark_success();
    return results;
  } catch (...) {
    lifecycle_.abort();
    try {
      invalidate_result();
    } catch (...) {
    }
    throw;
  }
}

void PreparedBatch::reset_execution() {
  if (lifecycle_.running() || lifecycle_.closed())
    throw std::logic_error("cannot reset a running or closed prepared batch");
  invalidate_result();
  if (auto* seeds = dynamic_cast<BatchWarmStartControls*>(this)) seeds->clear_warm_starts();
  if (lifecycle_.failed())
    lifecycle_.recover();
  else {
    auto binding = lifecycle_.binding();
    lifecycle_.invalidate();
    lifecycle_.bind(std::move(binding));
  }
}

void PreparedBatch::close_execution() {
  if (lifecycle_.closed()) return;
  if (lifecycle_.running()) throw std::logic_error("cannot close a running prepared batch");
  invalidate_result();
  lifecycle_.close();
}

void PreparedBatch::reject_execution() noexcept {
  if (lifecycle_.running() || lifecycle_.closed()) return;
  if (!lifecycle_.failed()) lifecycle_.abort();
  try {
    invalidate_result();
  } catch (...) {
  }
}
}  // namespace generativeqc::methods
