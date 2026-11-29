#pragma once

#include <cstddef>
#include <cstdint>

#include "runtime/bounded_workspace.hpp"
#include "scf/cuda/direct_metadata.hpp"
#include "scf/direct_task_layout.hpp"

namespace generativeqc::scf {

// A lower bound, not the compiler-selected PSSS block size. The packer checks
// that its emitted schedule actually visits at least this many ket entries.
inline constexpr std::size_t kKsMinimumResidentPsssKetChunk = 32;

/** Quote host shell-pair metadata and any resident PSSS schedule.
 * A topology proven too large for the fixed queue only retains pair metadata
 * plus the optional resident-bra schedule of the bounded force provider. Its
 * logical quartet count is a prefix/dispatch value, not a host array extent.
 */
inline std::size_t cuda_ks_shell_schedule_host_capacity(std::size_t shell_pairs) {
  using runtime::size_add;
  using runtime::size_mul;
  const auto pair_bytes = size_mul(2048, shell_pairs);
  const auto quartets = size_mul(shell_pairs, size_add(shell_pairs, 1)) / 2;
  if (!detail::direct_topology_requires_bounded_streaming(quartets))
    return size_add(pair_bytes, size_mul(2048, size_mul(shell_pairs, shell_pairs)));

  // Bras (p-s) and kets (s-s) are disjoint. Their product is maximized by
  // an even split; adding one chunk per possible bra covers rounding even
  // when the actual split differs. The optional builder counts its exact
  // byte budget before reserving these vectors, unlike the fixed queue.
  const auto half = shell_pairs / 2;
  const auto chunk_count = size_add(shell_pairs - half, kKsMinimumResidentPsssKetChunk - 1) /
                           kKsMinimumResidentPsssKetChunk;
  const auto task_count = size_add(size_mul(half, chunk_count), shell_pairs);
  const auto residents = size_add(size_mul(task_count, sizeof(cuda_execution::PsssResidentTask)),
                                  size_mul(shell_pairs, sizeof(std::uint32_t)));
  // Cover concurrent host preparation/upload staging copies of this inventory.
  return size_add(pair_bytes, size_mul(2, residents));
}

}  // namespace generativeqc::scf
