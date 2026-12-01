#ifndef GENERATIVEQC_DFT_COSX_FOCK_PROVIDER_HPP
#define GENERATIVEQC_DFT_COSX_FOCK_PROVIDER_HPP

#include <cstddef>
#include <memory>
#include <vector>

#include "dft/cuda_cosx.hpp"
#include "dft/grid.hpp"
#include "scf/fock_prepared.hpp"

namespace generativeqc::dft {

struct CosxFockPreparationDiagnostic {
  scf::ResolvedFockBuild strategy{};
  scf::FockPreparationDiagnostic coulomb{};
  CudaCosxStagingDiagnostic exchange{};
  CudaCosxMolecularDerivativeDiagnostic derivative{};
  std::size_t device_bytes{}, derivative_peak_device_bytes{}, device_budget_bytes{}, tile_points{};
  /** Additional capacity passed to the shared exchange owner, not a provider
   * choice. Preparation may retain less and keep the generated recipe. */
  std::size_t exchange_budget_bytes{}, contraction_peak_host_bytes{};
};

/** DFT-owned prepared composition of an existing J provider and CUDA COSX K.
 *
 * The mixed ResolvedFockBuild remains the mathematical authority. The SCF
 * layer never imports DFT/COSX implementation details: this adapter depends
 * downward on PreparedFockPlan for J and returns the shared DirectJkMatrices
 * consumed by ordinary Fock/energy assembly.
 */
class PreparedCosxFockPlan {
 public:
  PreparedCosxFockPlan(const core::System& orbital, const core::System* auxiliary,
                       scf::ResolvedFockBuild strategy, std::size_t tile_points, int device_id,
                       std::size_t device_budget_bytes = 0);
  ~PreparedCosxFockPlan();
  PreparedCosxFockPlan(const PreparedCosxFockPlan&) = delete;
  PreparedCosxFockPlan& operator=(const PreparedCosxFockPlan&) = delete;

  const scf::ResolvedFockBuild& strategy() const noexcept;
  const core::System& system() const noexcept;
  const integrals::IntegralData& one_electron() const noexcept;
  /** Same RI-J owner used by COSX SCF and its stationary response. */
  const scf::PreparedFockPlan& coulomb_plan() const noexcept;
  /** Exact orbital-system identity used by shared host-controlled KS consumers. */
  bool matches_system(const core::System& system) const noexcept;
  /** Host numerical buffers retained by the Coulomb owner and dedicated COSX grid. */
  std::size_t cpu_observation_capacity() const noexcept;
  const MolecularGrid& grid() const noexcept;
  const CosxFockPreparationDiagnostic& diagnostic() const noexcept;

  scf::DirectJkMatrices build(const std::vector<double>& density,
                              const std::vector<double>& beta = {});
  /** Split fixed-density molecular derivatives by the physical J/K source.
   * This is the stationary-gradient seam: scientific coefficients are applied
   * exactly once by the same prepared providers used by value-side SCF. */
  scf::FockEnergyDerivativeComponents energy_derivative_components(
      const std::vector<double>& density, const std::vector<double>& beta = {});
  /** Fixed-density two-electron molecular gradient using exactly the prepared
   * RI-J/COSX-K semantics. One-electron/Pulay/nuclear terms remain method-owned. */
  std::vector<double> energy_derivative(const std::vector<double>& density,
                                        const std::vector<double>& beta = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace generativeqc::dft

#endif
