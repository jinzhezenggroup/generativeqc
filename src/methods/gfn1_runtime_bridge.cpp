#include "methods/gfn1_runtime_bridge.hpp"

#include <memory>
#include <utility>

#include "model/gfn1/gfn1_cpu_execution.hpp"

namespace generativeqc::methods::detail {
namespace {

Gfn1RuntimeStatus map_native_status(generativeqc_xtb_status_t status) noexcept {
  switch (status) {
    case GENERATIVEQC_XTB_STATUS_SUCCESS:
      return Gfn1RuntimeStatus::kSuccess;
    case GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT:
      return Gfn1RuntimeStatus::kInvalidArgument;
    case GENERATIVEQC_XTB_STATUS_BACKEND_UNAVAILABLE:
      return Gfn1RuntimeStatus::kBackendUnavailable;
    case GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED:
      return Gfn1RuntimeStatus::kNotSupported;
    case GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED:
      return Gfn1RuntimeStatus::kNotImplemented;
    case GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED:
      return Gfn1RuntimeStatus::kAllocationFailed;
    case GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED:
      return Gfn1RuntimeStatus::kNotConverged;
    case GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED:
      return Gfn1RuntimeStatus::kEigensolverFailed;
    case GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR:
    default:
      return Gfn1RuntimeStatus::kInternalError;
  }
}

}  // namespace

struct Gfn1RuntimeBridge::Impl {
  generativeqc::xtb::detail::gfn1::Gfn1CpuExecutionCache cache;
};

Gfn1RuntimeBridge::Gfn1RuntimeBridge() : impl_(std::make_unique<Impl>()) {}
Gfn1RuntimeBridge::~Gfn1RuntimeBridge() = default;
Gfn1RuntimeBridge::Gfn1RuntimeBridge(Gfn1RuntimeBridge&&) noexcept = default;
Gfn1RuntimeBridge& Gfn1RuntimeBridge::operator=(Gfn1RuntimeBridge&&) noexcept = default;

Gfn1RuntimeResult Gfn1RuntimeBridge::execute(const Gfn1RuntimeRequest& request) {
  generativeqc::xtb::detail::gfn1::Gfn1CpuRequest native_request;
  native_request.atomic_numbers = request.atomic_numbers;
  native_request.positions = request.positions;
  native_request.charge = request.charge;
  native_request.multiplicity = request.multiplicity;
  native_request.compute_forces = request.compute_forces;
  native_request.use_warm_start = request.use_warm_start;
  native_request.update_warm_state = request.update_warm_state;
  native_request.allow_warm_fallback = request.allow_warm_fallback;
  native_request.maximum_iterations = request.maximum_iterations;
  native_request.mixer_history = request.mixer_history;
  native_request.energy_tolerance = request.energy_tolerance;
  native_request.charge_tolerance = request.charge_tolerance;

  auto native_result = impl_->cache.execute(native_request);
  Gfn1RuntimeResult result;
  result.status = map_native_status(native_result.status);
  result.detail = std::move(native_result.detail);
  result.energy = native_result.energy;
  result.forces = std::move(native_result.forces);
  result.iterations = native_result.iterations;
  result.converged = native_result.converged;
  result.warm_start_used = native_result.warm_start_used;
  result.warm_start_fallback = native_result.warm_start_fallback;
  return result;
}

void Gfn1RuntimeBridge::clear_warm_states() noexcept {
  if (impl_) impl_->cache.clear_warm_checkpoints();
}

bool gfn1_runtime_model_electron_count(std::span<const std::int32_t> atomic_numbers, int charge,
                                       std::int64_t& out_electrons) noexcept {
  return generativeqc::xtb::detail::gfn1::gfn1_model_electron_count(atomic_numbers, charge,
                                                                    out_electrons);
}

const char* gfn1_runtime_status_name(Gfn1RuntimeStatus status) noexcept {
  switch (status) {
    case Gfn1RuntimeStatus::kSuccess:
      return "success";
    case Gfn1RuntimeStatus::kInvalidArgument:
      return "invalid argument";
    case Gfn1RuntimeStatus::kBackendUnavailable:
      return "backend unavailable";
    case Gfn1RuntimeStatus::kNotSupported:
      return "not supported";
    case Gfn1RuntimeStatus::kNotImplemented:
      return "not implemented";
    case Gfn1RuntimeStatus::kAllocationFailed:
      return "allocation failed";
    case Gfn1RuntimeStatus::kNotConverged:
      return "SCC did not converge";
    case Gfn1RuntimeStatus::kEigensolverFailed:
      return "eigensolver failed";
    case Gfn1RuntimeStatus::kInternalError:
      return "internal error";
  }
  return "internal error";
}

}  // namespace generativeqc::methods::detail
