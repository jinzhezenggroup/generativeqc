#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "scf/cuda/direct_coulomb.hpp"
#include "scf/cuda/direct_metadata.hpp"
#include "scf/cuda/packed_basis.hpp"

namespace generativeqc::scf::cuda_execution {

/** Launch parameters for the Rys-quadrature direct J/K value engine.
 *
 * Covers all 55 symmetry-canonical s/p/d/f shell-quartet classes (L_total <= 12,
 * nroots <= 7) in strict FP64 over the existing GeneratedShellPairStream and
 * PrimitivePairData caches. Supports Full J, Full K, Long/Short-Range K, and
 * single-pass fused Full J + Full K + Range K without extra device allocations.
 */
struct DirectRysValueLaunch {
  cudaStream_t stream{};
  unsigned worker_blocks{};
  DeviceBatch batch{};
  const GeneratedShellPairStream* topology{};
  double screening_tolerance{};
  const double* schwarz_bounds{};
  bool unrestricted{};
  const double* total_density{};  // [batch, nbf, nbf], used when coulomb_out != nullptr
  const double* spin_density{};   // [batch, spins, nbf, nbf], used for K outputs
  const std::uint8_t* active{};
  double* coulomb_out{};  // [batch, nbf, nbf]
  double* full_k_out{};   // [batch, spins, nbf, nbf] (raw positive K)
  double* range_k_out{};  // [batch, spins, nbf, nbf] (raw positive LR/SR K)
  DirectCoulombRange range_op{DirectCoulombRange::Full};
  double omega{};
  // Canonical quartet class bitmasks [0..54]: skip_class_mask omits classes
  // already handled by another owner (e.g. AOT s/p/d kernels).
  std::uint64_t skip_class_mask{};
  std::uint64_t present_class_mask{};
  // Optional caller-owned device scratch word (`class_heads[0]` is cleared and used only as a
  // density-symmetry flag during restricted exchange dispatch; otherwise untouched and never a
  // Rys work census).
  std::uint32_t* class_heads{};
  // Diagnostic singleton restricted erf action, with mirrored canonical AO
  // bounds and shell maxima sorted by those same bounds.
  bool geometry_only{};
  std::uint64_t* diagnostic_launched_classes{};  // host bitset
};

cudaError_t launch_direct_rys_values(const DirectRysValueLaunch& req);

}  // namespace generativeqc::scf::cuda_execution
