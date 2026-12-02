#pragma once

#include <cstdint>
#include <span>

#include "generativeqc/generativeqc.h"

namespace generativeqc::dft::dispersion {

/// Capacity metadata for the production D3 owner without generated table dependencies.
struct D3ResourceUsage {
  std::uint64_t plan_host_bytes{};
  std::uint64_t execution_host_bytes{};
  std::uint64_t device_bytes{};
  std::uint64_t table_bytes{};
  std::uint64_t workspace_bytes{};
  std::uint64_t maximum_bytes{};
  std::uint64_t total_atoms{};
  std::uint32_t system_count{};
  std::uint32_t maximum_atoms{};
};

/** Shape-only capacity of the production ragged owner, without allocation or
 * backend initialization. Counts must describe a realizable nonempty uint32
 * ragged batch within the replay and allocation extents. No budget is admitted here;
 * prepare() supplies maximum_bytes and applies the local retained-owner cap.
 */
D3ResourceUsage d3_resource_usage(generativeqc_backend backend, std::uint64_t systems,
                                  std::uint64_t atoms, std::uint64_t maximum_atoms);

/** Capacity of KS's simultaneously retained one-system correction owners.
 * This differs from a standalone ragged D3Plan: each CUDA owner has its own
 * tables, and each CPU owner has its own execution allowance. maximum_bytes
 * reports the minimum aggregate cap under KS's equal-per-item budget rule.
 * Geometry rebuild destroys the old item before constructing its replacement.
 */
D3ResourceUsage ks_d3_resource_usage(generativeqc_backend backend,
                                     std::span<const std::uint32_t> atom_counts);

}  // namespace generativeqc::dft::dispersion
