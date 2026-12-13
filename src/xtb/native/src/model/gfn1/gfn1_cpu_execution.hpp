#ifndef GENERATIVEQC_XTB_MODEL_GFN1_CPU_EXECUTION_HPP
#define GENERATIVEQC_XTB_MODEL_GFN1_CPU_EXECUTION_HPP

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "runtime/types.hpp"

namespace generativeqc::xtb::detail::gfn1 {

/**
 * Compute the integer GFN1-xTB model electron count from the pinned GFN1 shell
 * reference occupations minus the net molecular charge.
 *
 * Returns false if any atomic number is outside the GFN1 element table (1..86)
 * or if the summed occupations cannot be represented cleanly.
 */
[[nodiscard]] bool gfn1_model_electron_count(std::span<const std::int32_t> atomic_numbers,
                                             int charge, std::int64_t& electron_count) noexcept;

/**
 * Request for one single-molecule GFN1-xTB CPU evaluation.
 *
 * Positions are atom-major Cartesian coordinates in bohr. Following the
 * standard tblite/xTB and public GFN2-xTB contract, spin_channels defaults to 1
 * (shared spatial orbitals with separate alpha/beta occupations from
 * multiplicity); callers may explicitly request spin_channels = 2 to enable
 * shell spin polarization with tblite's spin constants.
 */
struct Gfn1CpuRequest {
  std::span<const std::int32_t> atomic_numbers;
  std::span<const double> positions;
  int charge = 0;
  unsigned multiplicity = 1u;
  std::int32_t spin_channels = 1;
  bool compute_forces = false;
  bool compute_atomic_charges = false;
  std::int32_t maximum_iterations = 250;
  std::int32_t mixer_history = 8;
  double energy_tolerance = 1.0e-10;
  double charge_tolerance = 1.0e-8;
  double electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;
  bool use_warm_start = false;
  bool update_warm_state = false;
  bool allow_warm_fallback = true;
};

/**
 * Outcome of one GFN1-xTB CPU evaluation, including per-term energy breakdown
 * for independent scientific verification.
 */
struct Gfn1CpuResult {
  generativeqc_xtb_status_t status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  std::string detail;
  double energy = 0.0;
  double electronic_energy = 0.0;
  double repulsion_energy = 0.0;
  double dispersion_energy = 0.0;
  double halogen_energy = 0.0;
  std::vector<double> forces;
  std::vector<double> atomic_charges;
  std::vector<double> shell_charges;
  std::uint32_t iterations = 0u;
  bool converged = false;
  bool workspace_reused = false;
  bool warm_start_used = false;
  bool warm_start_fallback = false;
};

/**
 * Reusable CPU execution cache for GFN1-xTB.
 *
 * Caches topology-sealed plans (STO basis, overlap integral plan, H0 plan,
 * harmonic ES2 plan, wavefunction layout, eigensolver plan, Broyden mixer
 * plan, and optional spin-polarization plan) and aligned numerical workspaces
 * keyed by exact atomic-number sequence, charge, multiplicity, and mixer
 * controls. Optional warm-start checkpoints retain converged qsh vectors only.
 */
class Gfn1CpuExecutionCache {
 public:
  Gfn1CpuExecutionCache();
  ~Gfn1CpuExecutionCache();

  Gfn1CpuExecutionCache(const Gfn1CpuExecutionCache&) = delete;
  Gfn1CpuExecutionCache& operator=(const Gfn1CpuExecutionCache&) = delete;
  Gfn1CpuExecutionCache(Gfn1CpuExecutionCache&&) noexcept;
  Gfn1CpuExecutionCache& operator=(Gfn1CpuExecutionCache&&) noexcept;

  [[nodiscard]] Gfn1CpuResult execute(const Gfn1CpuRequest& request);
  void clear_warm_checkpoints() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace generativeqc::xtb::detail::gfn1

#endif  // GENERATIVEQC_XTB_MODEL_GFN1_CPU_EXECUTION_HPP
