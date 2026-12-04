#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "scf/cuda/direct_coulomb.hpp"
#include "scf/cuda/direct_metadata.hpp"
#include "scf/cuda/packed_basis.hpp"

namespace generativeqc::scf::cuda_execution {

/** Output channel layout for the Rys-quadrature direct force engine.
 *
 * All modes accumulate native forces (-dE/dR) into caller-owned device arrays
 * of stride `batch.total_atoms * 3`:
 * - FullCombined: 1 channel  [cj * J + ck_full * K_full]
 * - FullSeparate: 2 channels [cj * J, ck_full * K_full]
 * - LongRangeOnly: 1 channel [ck_lr * K_lr(omega)]
 * - FusedRsh:     3 channels [cj * J, ck_sr * K_sr(omega), ck_lr * K_lr(omega)]
 */
enum class DirectRysForceMode : std::uint32_t {
  FullCombined = 0,
  FullSeparate = 1,
  LongRangeOnly = 2,
  FusedRsh = 3,
};

struct DirectRysForceLaunch {
  cudaStream_t stream{};
  unsigned worker_blocks{};
  DeviceBatch batch{};
  const GeneratedShellPairStream* topology{};
  double screening_tolerance{};
  const double* schwarz_bounds{};
  bool unrestricted{};
  // Interleaved Cartesian spin density [batch, spins, nbf, nbf] (plan.direct_spin).
  const double* spin_density{};
  const std::uint8_t* active{};
  // Device force output: [channels, total_atoms * 3], pre-zeroed by caller.
  double* force_out{};
  DirectRysForceMode mode{DirectRysForceMode::FullCombined};
  double coulomb_coefficient{};
  double exchange_coefficient{};       // Full K coeff (Full modes) or SR K coeff (FusedRsh)
  double long_exchange_coefficient{};  // LR K coeff (LongRangeOnly / FusedRsh)
  double omega{};
  // Canonical quartet class bitmasks [0..54].
  std::uint64_t skip_class_mask{};
  std::uint64_t present_class_mask{};
  // Device work counters [55] (caller-owned, zeroed by launcher).
  std::uint32_t* class_heads{};
};

cudaError_t launch_direct_rys_derivatives(const DirectRysForceLaunch& req);

}  // namespace generativeqc::scf::cuda_execution
