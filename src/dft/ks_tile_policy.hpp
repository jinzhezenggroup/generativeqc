#pragma once

#include <cstddef>

#include "dft/compact_range_df_policy.hpp"
#include "runtime/cuda_fp64_matrix_policy.hpp"

namespace generativeqc::dft {

/** Tile-aligned bisection reduces active-AO unions for large semilocal grids.
 * Qualify the strict restricted, gradient-bearing, low-FP64-throughput domain
 * independently of functional identity, exact-exchange fraction or work jets.
 * Full-rate FP64 providers, mixed precision, public resource promises and
 * smaller grids keep center grouping until their endpoints are qualified. Spatial
 * storage admission and canonical force-view ownership remain with the caller.
 */
constexpr bool automatic_ks_spatial_bisection(bool qualified_rks_fp64, bool unconstrained,
                                              bool range_separated, std::size_t ao_jets,
                                              std::size_t nao, std::size_t points,
                                              int compute_major, int fp32_fp64_ratio) noexcept {
  return qualified_rks_fp64 && unconstrained && !range_separated && ao_jets >= 4 && nao >= 512 &&
         points >= (1U << 19) && compute_major >= 8 && fp32_fp64_ratio > 2;
}

/** Large grids with compact GGA panels amortize two tile launches at once.
 * At 256 AOs, four FP64 AO jets for 2048 points occupy at most 16 MiB. */
constexpr bool compact_gga_grid(std::size_t nao, std::size_t points) noexcept {
  return nao > 0 && nao <= 256 && points >= (1U << 19);
}

/** Compact, gradient-dependent RKS can amortize XC dispatch across larger panels.
 * Kinetic-energy-density work uses more AO jets and retains the incumbent tile.
 * The caller admits the fitted and exact Direct owners independently. */
constexpr bool compact_gradient_scf_grid(std::size_t nao, std::size_t points,
                                         bool requires_tau) noexcept {
  return !requires_tau && nao > 0 && nao <= 128 && points >= (1U << 16) && points <= (1U << 20);
}

/** Low-FP64 high-SM devices benefit from larger XC panels on compact grids.
 * GGA/hybrid RKS admits up to 256 AOs; UKS (2 spin channels) and meta-GGA
 * (requires_tau) stay within 128 AOs because wider AO domains lose active-AO
 * spatial locality in point-batch execution. */
constexpr bool compact_gradient_scf_low_fp64_grid(std::size_t nao, std::size_t points,
                                                  bool requires_tau,
                                                  std::size_t spin_channels = 1) noexcept {
  if (points < (1U << 16) || points > (1U << 20)) return false;
  if (!requires_tau && spin_channels == 1) return nao > 0 && nao <= 256;
  return (spin_channels == 1 || spin_channels == 2) && nao > 0 && nao <= 128;
}

/** Reserve the incumbent device headroom and two four-jet FP64 AO windows.
 * The reservation is advisory and uses live free bytes at preparation.
 * A raced allocation can still fall back to a smaller tile. */
constexpr bool compact_gradient_tile_fits(std::size_t nao, std::size_t tile,
                                          std::size_t available) noexcept {
  constexpr std::size_t reserve = 1ULL << 30;
  return nao > 0 && nao <= 128 && available >= reserve &&
         tile <= (available - reserve) / (2 * 4 * sizeof(double) * nao);
}

/** Bounded allocation-failure retreat step for automatic compact SCF tiles.
 * Meta-GGA skips intermediate tiles (2048..8192) because those fall into a
 * small compact point-batch valley on low-FP64 devices, retreating directly
 * from 16384 to 1024 and then to the conservative 256-point fallback. */
constexpr std::size_t compact_gradient_scf_retry_tile(std::size_t current_tile,
                                                      bool enlarged_compact_scf,
                                                      bool requires_tau) noexcept {
  if (enlarged_compact_scf && current_tile > 1024) return requires_tau ? 1024 : current_tile / 2;
  return 256;
}

constexpr std::size_t compact_gradient_scf_tile(std::size_t nao, std::size_t points,
                                                bool requires_tau, std::size_t available,
                                                int compute_major, int fp32_fp64_ratio,
                                                bool compact_range_df = false,
                                                std::size_t spin_channels = 1) noexcept {
  if (compact_gradient_scf_low_fp64_grid(nao, points, requires_tau, spin_channels) &&
      compute_major >= 8 && fp32_fp64_ratio > 2) {
    constexpr std::size_t reserve = 1ULL << 30;
    // Charge AO jets (4) plus spin-resolved work jets (4 * spin_channels).
    // For RKS (spin_channels == 1) this preserves 2 * 4 * sizeof(double) * nao.
    const std::size_t bytes_per_point = (1 + spin_channels) * 4 * sizeof(double) * nao;
    if (requires_tau) return available >= reserve + bytes_per_point * 16384 ? 16384 : 1024;
    if (available >= reserve + bytes_per_point * 16384) return 16384;
    if (available >= reserve + bytes_per_point * 8192) return 8192;
    if (available >= reserve + bytes_per_point * 4096) return 4096;
    if (available >= reserve + bytes_per_point * 2048) return 2048;
    return 1024;
  }
  if (spin_channels != 1 || !compact_gradient_scf_grid(nao, points, requires_tau) ||
      !runtime::cuda_fp64_matrix_acceleration_supported(compute_major, fp32_fp64_ratio))
    return 1024;
  if (compact_range_df && compact_gradient_tile_fits(nao, kCompactRangeDfXcTile, available))
    return kCompactRangeDfXcTile;
  if (compact_gradient_tile_fits(nao, 4096, available)) return 4096;
  if (compact_gradient_tile_fits(nao, 2048, available)) return 2048;
  return 1024;
}

constexpr std::size_t compact_range_df_force_tile(bool eligible, std::size_t nao,
                                                  std::size_t scf_tile, std::size_t incumbent,
                                                  std::size_t available) noexcept {
  return eligible && scf_tile > incumbent && compact_gradient_tile_fits(nao, scf_tile, available)
             ? scf_tile
             : incumbent;
}

/** Resolve the public automatic CUDA SCF tile without changing an explicit request.
 * Semilocal XC defaults to 1024 points. A fitted pure GGA with a compact AO
 * panel can use 2048 on a full-rate FP64 device. Numeric resource promises
 * retain their quoted 256-point owner.
 * Qualified nonlocal work on full-rate FP64 devices uses 1024 below 512 AOs.
 * The large nonlocal branch uses 512 fitted or 1024 Direct points. CPU callers
 * do not consult this CUDA policy.
 */
constexpr std::size_t automatic_ks_scf_tile(std::size_t requested, bool qualified_rks_fp64,
                                            bool unconstrained, std::size_t nao, std::size_t points,
                                            bool nonlocal, int compute_major, int fp32_fp64_ratio,
                                            bool fitted = true, bool pure_gga = false) noexcept {
  if (requested) return requested;
  if (unconstrained && !nonlocal) {
    if (qualified_rks_fp64 && fitted && pure_gga && compact_gga_grid(nao, points) &&
        runtime::cuda_fp64_matrix_acceleration_supported(compute_major, fp32_fp64_ratio))
      return 2048;
    return 1024;
  }
  if (!qualified_rks_fp64 || !unconstrained ||
      !runtime::cuda_fp64_matrix_acceleration_supported(compute_major, fp32_fp64_ratio))
    return 256;
  if (nao < 512) return 1024;
  if (points < (1U << 19)) return 256;
  return fitted ? 512 : 1024;
}

/** Force batching amortizes grid launches even without FP64 matrix hardware.
 * Keep the all-electron, through-d RKS domain separate from SCF admission.
 * The force owner quotes actual tile storage and can retry a bounded tile.
 * Small grids, old/unknown devices and resource promises keep the bounded tile.
 * The caller preserves explicit SCF inheritance before consulting this policy.
 */
constexpr std::size_t automatic_ks_force_tile(bool qualified_rks_fp64, bool unconstrained,
                                              bool all_electron, std::size_t maximum_angular,
                                              std::size_t atoms, std::size_t nao,
                                              std::size_t points, int compute_major) noexcept {
  return qualified_rks_fp64 && unconstrained && all_electron && maximum_angular <= 2 &&
                 atoms >= 48 && nao >= 512 && points >= (1U << 19) && compute_major >= 8
             ? 1024
             : 256;
}

}  // namespace generativeqc::dft
