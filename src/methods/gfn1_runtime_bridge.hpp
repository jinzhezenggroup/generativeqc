#ifndef GENERATIVEQC_METHODS_GFN1_RUNTIME_BRIDGE_HPP
#define GENERATIVEQC_METHODS_GFN1_RUNTIME_BRIDGE_HPP

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace generativeqc::methods::detail {

enum class Gfn1RuntimeStatus : std::uint8_t {
  kSuccess = 0,
  kInvalidArgument,
  kBackendUnavailable,
  kNotSupported,
  kNotImplemented,
  kAllocationFailed,
  kNotConverged,
  kEigensolverFailed,
  kInternalError,
};

struct Gfn1RuntimeRequest {
  std::span<const std::int32_t> atomic_numbers;
  std::span<const double> positions;
  int charge = 0;
  unsigned multiplicity = 1u;
  bool compute_forces = false;
  bool use_warm_start = false;
  bool update_warm_state = false;
  bool allow_warm_fallback = true;
  std::int32_t maximum_iterations = 0;
  std::int32_t mixer_history = 0;
  double energy_tolerance = 0.0;
  double charge_tolerance = 0.0;
};

struct Gfn1RuntimeResult {
  Gfn1RuntimeStatus status = Gfn1RuntimeStatus::kInternalError;
  std::string detail;
  double energy = 0.0;
  std::vector<double> forces;
  unsigned iterations = 0u;
  bool converged = false;
  bool warm_start_used = false;
  bool warm_start_fallback = false;
};

/** Method-layer PIMPL bridge isolating xtb_method.cpp from native GFN1-xTB headers. */
class Gfn1RuntimeBridge {
 public:
  Gfn1RuntimeBridge();
  ~Gfn1RuntimeBridge();
  Gfn1RuntimeBridge(const Gfn1RuntimeBridge&) = delete;
  Gfn1RuntimeBridge& operator=(const Gfn1RuntimeBridge&) = delete;
  Gfn1RuntimeBridge(Gfn1RuntimeBridge&&) noexcept;
  Gfn1RuntimeBridge& operator=(Gfn1RuntimeBridge&&) noexcept;

  Gfn1RuntimeResult execute(const Gfn1RuntimeRequest& request);
  void clear_warm_states() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** Compute the GFN1-xTB valence/reference electron count for spin-parity admission. */
[[nodiscard]] bool gfn1_runtime_model_electron_count(std::span<const std::int32_t> atomic_numbers,
                                                     int charge,
                                                     std::int64_t& out_electrons) noexcept;

[[nodiscard]] const char* gfn1_runtime_status_name(Gfn1RuntimeStatus status) noexcept;

}  // namespace generativeqc::methods::detail

#endif
