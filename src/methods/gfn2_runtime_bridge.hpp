#ifndef GENERATIVEQC_METHODS_GFN2_RUNTIME_BRIDGE_HPP
#define GENERATIVEQC_METHODS_GFN2_RUNTIME_BRIDGE_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.hpp"

namespace generativeqc::methods::detail {

enum class Gfn2RuntimeBackend : std::uint8_t { kCpu = 1, kCuda = 2 };

enum class Gfn2RuntimeStatus : std::uint8_t {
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

enum class Gfn2SccStartMode : std::uint8_t { kFresh = 1, kWarm = 2 };

enum class Gfn2SccStateDisposition : std::uint32_t {
  kFreshRequested = 0u,
  kWarmStateReused = 1u,
  kWarmFallbackToFresh = 2u,
  kFreshNoPriorState = 3u,
  kFreshCleared = 4u,
  kFreshPriorSolveFailed = 5u,
  kFreshTopologyOrPolicyChanged = 6u,
  kFreshInvalidatedState = 7u,
};

struct Gfn2RuntimeOrbitals {
  core::System source_system;
  double electron_count = 0.0;
  double alpha_electron_count = 0.0;
  double beta_electron_count = 0.0;
  std::vector<double> overlap;
  /** Row-major C[source AO, orbital], with orbitals stored in ascending energy order. */
  std::vector<double> coefficients;
  /** Separate alpha then beta occupation rows, each of source AO/orbital extent. */
  std::vector<double> occupations;
};

struct Gfn2PeriodicEnergyDiagnostic {
  bool available = false;
  double total_energy = 0.0;
  double core_energy = 0.0;
  double es2_energy = 0.0;
  double es3_energy = 0.0;
  double aes2_energy = 0.0;
  double spin_energy = 0.0;
  double d4_two_body_energy = 0.0;
  double d4_atm_energy = 0.0;
  double repulsion_energy = 0.0;
  double entropy_energy = 0.0;
  double internal_energy = 0.0;
  double ewald_alpha_es2 = 0.0;
  double ewald_alpha_aes2 = 0.0;
};

struct Gfn2RuntimeRequest {
  std::span<const std::int32_t> atomic_numbers;
  std::span<const double> positions;
  int charge = 0;
  unsigned multiplicity = 1u;
  bool compute_forces = false;
  bool compute_atomic_charges = false;
  bool compute_point_charge_forces = false;
  bool compute_orbitals = false;
  Gfn2SccStartMode scc_start_mode = Gfn2SccStartMode::kFresh;
  bool update_warm_state = true;
  bool allow_warm_fallback = true;
  std::int32_t maximum_iterations = 0;
  std::int32_t mixer_history = 0;
  double energy_tolerance = 0.0;
  double charge_tolerance = 0.0;
  core::PeriodicBoundary periodic{};
  bool compute_stress = false;
  const core::ExternalElectrostatics* external_electrostatics = nullptr;
  // GFN2 hydrogen chemical hardness (Hartree); matches libxTB mmhardness=0 convention.
  double point_charge_hardness = 0.405771;
};

struct Gfn2RuntimeResult {
  Gfn2RuntimeStatus status = Gfn2RuntimeStatus::kInternalError;
  std::string detail;
  double energy = 0.0;
  std::vector<double> forces;
  std::optional<std::array<double, 9>> stress;
  std::vector<double> atomic_charges;
  std::vector<double> point_charge_forces;
  std::optional<Gfn2RuntimeOrbitals> orbitals;
  std::optional<Gfn2PeriodicEnergyDiagnostic> periodic_energy_diagnostic;
  unsigned iterations = 0u;
  bool converged = false;
  bool workspace_reused = false;
  bool warm_scc_state_used = false;
  bool warm_scc_fallback = false;
  Gfn2SccStateDisposition scc_state_disposition = Gfn2SccStateDisposition::kFreshRequested;
};

struct Gfn2RuntimeBatchItemRequest {
  std::span<const std::int32_t> atomic_numbers;
  std::span<const double> positions;
  int charge = 0;
  unsigned multiplicity = 1u;
  bool active = true;
  bool warm_start = false;
  bool update_warm_state = true;
  core::PeriodicBoundary periodic{};
  const core::ExternalElectrostatics* external_electrostatics = nullptr;
};

struct Gfn2RuntimeBatchRequest {
  std::span<const Gfn2RuntimeBatchItemRequest> items;
  bool compute_forces = false;
  bool compute_atomic_charges = false;
  bool compute_point_charge_forces = false;
  bool allow_warm_fallback = true;
  std::int32_t maximum_iterations = 0;
  std::int32_t mixer_history = 0;
  double energy_tolerance = 0.0;
  double charge_tolerance = 0.0;
  bool compute_stress = false;
  // GFN2 hydrogen chemical hardness (Hartree); matches libxTB mmhardness=0 convention.
  double point_charge_hardness = 0.405771;
};

struct Gfn2RuntimeBatchItemResult {
  Gfn2RuntimeStatus status = Gfn2RuntimeStatus::kInternalError;
  std::string detail;
  double energy = 0.0;
  std::vector<double> forces;
  std::optional<std::array<double, 9>> stress;
  std::vector<double> atomic_charges;
  std::vector<double> point_charge_forces;
  std::optional<Gfn2PeriodicEnergyDiagnostic> periodic_energy_diagnostic;
  unsigned iterations = 0u;
  bool converged = false;
  bool workspace_reused = false;
  bool warm_scc_state_used = false;
  bool warm_scc_fallback = false;
  Gfn2SccStateDisposition scc_state_disposition = Gfn2SccStateDisposition::kFreshRequested;
};

struct Gfn2RuntimeBatchResult {
  Gfn2RuntimeStatus status = Gfn2RuntimeStatus::kInternalError;
  std::string detail;
  std::vector<Gfn2RuntimeBatchItemResult> items;
};

class Gfn2RuntimeBridge : public core::ContextWorkspace {
 public:
  Gfn2RuntimeBridge(Gfn2RuntimeBackend backend, int device_id);
  ~Gfn2RuntimeBridge() override;

  Gfn2RuntimeBridge(const Gfn2RuntimeBridge&) = delete;
  Gfn2RuntimeBridge& operator=(const Gfn2RuntimeBridge&) = delete;
  Gfn2RuntimeBridge(Gfn2RuntimeBridge&&) noexcept;
  Gfn2RuntimeBridge& operator=(Gfn2RuntimeBridge&&) noexcept;

  [[nodiscard]] Gfn2RuntimeResult execute(const Gfn2RuntimeRequest& request);
  [[nodiscard]] Gfn2RuntimeBatchResult execute_batch(const Gfn2RuntimeBatchRequest& request);
  void clear_warm_states() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] bool gfn2_runtime_model_electron_count(std::span<const std::int32_t> atomic_numbers,
                                                     int charge,
                                                     std::int64_t& out_electrons) noexcept;

[[nodiscard]] const char* gfn2_runtime_status_name(Gfn2RuntimeStatus status) noexcept;
[[nodiscard]] const char* gfn2_scc_state_disposition_name(
    Gfn2SccStateDisposition disposition) noexcept;

}  // namespace generativeqc::methods::detail

#endif
