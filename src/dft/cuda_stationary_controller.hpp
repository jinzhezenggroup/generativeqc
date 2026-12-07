#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "dft/ao_grid_work.hpp"
#include "dft/cuda_ks.hpp"
#include "dft/cuda_stationary_binding.hpp"
#include "runtime/resource_ledger.hpp"
#include "scf/direct_force_precision.hpp"

namespace generativeqc::dft {
struct CudaStationaryResources {
  std::size_t device_upper_bytes{}, stationary_numeric_bytes{}, grid_numeric_bytes{};
  std::size_t grid_provider_retained_bytes{}, grid_prepare_device_delta{};
  std::size_t grid_provider_allowance_bytes{};
  std::size_t minimum_device_bytes{};
  std::size_t ao_map_host_bytes{};
  std::size_t force_tile_points{};
  std::size_t erf_spectral_panel{};
  bool erf_capacity_spectral_panel{};
  /** Optional center/phase geometry cache selected from the same fleet budget. */
  bool cached_geometry{};
  std::array<std::uint64_t, 24> stationary_work{};
  std::array<std::uint64_t, 3> point_work{};
  /** Last force call: exact-key comparisons, hits, and executed VV10 pair sweeps. */
  std::array<std::uint64_t, 3> nonlocal_pair_work{};
  AoGridWork grid_work;
};

/** Complete native Direct stationary source controller, not an admission rule.
 * Reuses the generated profile and native grid/integral owners. It never exports
 * dense D/W or sums sources on the host. The owning calculation supplies the
 * authenticated resident frame and must remain locked/alive through completion.
 * Prepared owners share their immutable scientific rule with descriptor sizing;
 * the private endpoint also permits focused scientific/resource qualification.
 * Arena checks alone never establish complete endpoint performance or RSS. */
class CudaStationaryController {
 public:
  CudaStationaryController(const core::System& system, const AoBasis& basis,
                           const MolecularGrid& grid, const CudaStationaryBinding& binding,
                           int device, std::size_t tile_points, std::size_t maximum_device_bytes,
                           const MolecularGrid* nonlocal_grid = nullptr);
  ~CudaStationaryController();
  CudaStationaryController(const CudaStationaryController&) = delete;
  CudaStationaryController& operator=(const CudaStationaryController&) = delete;

  generativeqc_status gradient(
      const CudaKsResidentDensityBinding& density,
      const CudaKsResidentStationaryWeightsBinding& weights, const scf::PreparedFockPlan& fock,
      const std::function<bool()>& token_current, std::vector<double>& output, std::string& detail,
      bool allow_spatial_default = false, scf::DirectForcePrecisionRequest* precision = nullptr,
      const scf::ResolvedFockBuild* range = nullptr,
      const CudaKsResidentNonlocalFeaturesBinding* nonlocal = nullptr,
      const scf::PreparedFockPlan* range_provider = nullptr,
      const CudaKsResidentFittedProjectionBinding* fitted_projection = nullptr,
      const CudaKsResidentOccupiedFactorBinding* occupied_factor = nullptr,
      bool compact_range_df = false);
  const CudaStationaryResources& resources() const noexcept { return resources_; }
  /** Attach the optional FP64 geometry cache to the identical live primary
   * grid binding. Both private owners must remain exclusively borrowed. */
  void attach_center_pairs(CudaKsResidentGridBinding& grid) const noexcept;

 private:
  void close() noexcept;
  int device_{};
  const CudaStationaryBinding* binding_{};
  CudaMolecularGridView quadrature_;
  std::size_t aos_{}, tile_points_{}, points_per_atom_{};
  std::size_t mixed_grid_budget_{}, mixed_grid_bytes_{};
  double coincident_tolerance_{};
  std::vector<double> centers_, charges_;
  core::System system_;
  std::size_t maximum_device_bytes_{};
  std::size_t ao_map_device_bytes_{};
  void *grid_{}, *stationary_{};
  bool indexed_grid_{};
  std::optional<runtime::DeviceProviderAllowance> grid_provider_allowance_;
  std::optional<runtime::DeviceProviderAllowance> mixed_grid_provider_allowance_;
  CudaStationaryResources resources_;
  CudaKsResidentDensityBinding center_pair_token_;
  std::uint64_t center_pair_epoch_{};
  struct NonlocalOwner;
  std::unique_ptr<NonlocalOwner> nonlocal_;
};
}  // namespace generativeqc::dft
