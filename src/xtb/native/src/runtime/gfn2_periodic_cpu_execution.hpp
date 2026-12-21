#ifndef GENERATIVEQC_XTB_RUNTIME_GFN2_PERIODIC_CPU_EXECUTION_HPP
#define GENERATIVEQC_XTB_RUNTIME_GFN2_PERIODIC_CPU_EXECUTION_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "runtime/cpu_isa.hpp"
#include "runtime/gfn2_warm_control.hpp"
#include "runtime/types.hpp"

namespace generativeqc::xtb::detail {

/** Decomposed periodic GFN2-xTB energy diagnostics (all energies in Hartree). */
struct Gfn2PeriodicEnergyDiagnostics {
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

/** Single periodic 3-D Gamma-point GFN2-xTB system request (atomic units). */
struct Gfn2PeriodicSystemRequest {
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> positions;
  std::array<double, 9> lattice{};
  std::array<bool, 3> pbc{true, true, true};
  int charge = 0;
  std::int32_t unpaired_electrons = 0;
  bool active = true;
  bool warm_start = false;
  bool update_warm_state = true;
};

/** Batch request for CPU 3-D Gamma-point periodic GFN2-xTB execution. */
struct Gfn2PeriodicBatchRequest {
  std::vector<Gfn2PeriodicSystemRequest> systems;
  bool compute_forces = false;
  bool compute_stress = false;
  bool compute_atomic_charges = false;
  bool allow_warm_fallback = true;
  std::int32_t maximum_iterations = 250;
  std::int32_t mixer_history = 8;
  double mixer_damping = 0.4;
  double charge_tolerance = 1.0e-6;
  double energy_tolerance = 1.0e-8;
  double electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;
  /** Optional positive overrides for Ewald splitting parameters (Bohr^-1) used
   *  for alpha-invariance qualification; <= 0 selects automatic optimal alpha. */
  double ewald_alpha_es2_override = 0.0;
  double ewald_alpha_aes2_override = 0.0;
};

/** Per-system result for CPU 3-D Gamma-point periodic GFN2-xTB execution. */
struct Gfn2PeriodicSystemResult {
  generativeqc_xtb_status_t status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  std::string detail;
  double energy = 0.0;
  std::vector<double> forces;
  std::array<double, 9> stress{};
  bool stress_available = false;
  std::vector<double> atomic_charges;
  std::int32_t iterations = 0;
  bool converged = false;
  bool workspace_reused = false;
  bool warm_scc_state_used = false;
  bool warm_scc_fallback = false;
  Gfn2SccDisposition scc_disposition = Gfn2SccDisposition::kFreshRequested;
  Gfn2PeriodicEnergyDiagnostics diagnostics;
};

/** Persistent context-owned cache for CPU periodic GFN2-xTB execution.
 *
 *  Retains topology plans and per-system warm checkpoints while invalidating
 *  warm states whenever either topology, solver policy, or the unit cell
 *  lattice changes.
 */
class Gfn2PeriodicCpuExecutionCache {
 public:
  explicit Gfn2PeriodicCpuExecutionCache(
      generativeqc::runtime::CpuIsa cpu_isa = generativeqc::runtime::CpuIsa::kBaseline);
  ~Gfn2PeriodicCpuExecutionCache();

  Gfn2PeriodicCpuExecutionCache(const Gfn2PeriodicCpuExecutionCache&) = delete;
  Gfn2PeriodicCpuExecutionCache& operator=(const Gfn2PeriodicCpuExecutionCache&) = delete;

  void clear_warm_checkpoints() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  friend generativeqc_xtb_status_t execute_periodic_gfn2_cpu(
      Gfn2PeriodicCpuExecutionCache& cache, const Gfn2PeriodicBatchRequest& request,
      std::vector<Gfn2PeriodicSystemResult>& results, std::string& error);
};

/** Execute a 3-D Gamma-point periodic GFN2-xTB CPU energy batch. */
generativeqc_xtb_status_t execute_periodic_gfn2_cpu(Gfn2PeriodicCpuExecutionCache& cache,
                                                    const Gfn2PeriodicBatchRequest& request,
                                                    std::vector<Gfn2PeriodicSystemResult>& results,
                                                    std::string& error);

}  // namespace generativeqc::xtb::detail

#endif  // GENERATIVEQC_XTB_RUNTIME_GFN2_PERIODIC_CPU_EXECUTION_HPP
