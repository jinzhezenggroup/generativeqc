#pragma once

#include <cstdint>
#include <span>

#include "generativeqc/generativeqc.h"

namespace generativeqc::dft::dispersion {

/** Shared admission for a complete production correction, before allocating. */
bool d4_runtime_atom_count_indexable(generativeqc_backend backend, std::uint64_t atoms);

/// Capacity metadata for the production D4 owner without generated kernel dependencies.
struct D4ResourceUsage {
  std::uint64_t plan_host_bytes{};
  std::uint64_t execution_host_bytes{};
  std::uint64_t device_bytes{};
  std::uint64_t table_bytes{};
  std::uint64_t workspace_bytes{};
  std::uint64_t maximum_bytes{};
  std::uint64_t total_atoms{};
  std::uint32_t system_count{};
  std::uint32_t maximum_atoms{};
  std::uint32_t worker_blocks{};
  std::uint32_t workspace_slots{};
};

struct R2scan3cCorrectionResourceUsage {
  D4ResourceUsage d4;
  std::uint64_t gcp_host_bytes{};
  std::uint64_t gcp_device_bytes{};
  std::uint64_t minimum_maximum_bytes{};
};

/** Allocation-free capacity for the same bounded ragged schedule as D4Plan.
 * Invalid shapes throw invalid_argument; a budget below the minimum schedule
 * throws bad_alloc. CUDA is a metadata selector even in CPU-only builds.
 */
D4ResourceUsage d4_resource_usage(generativeqc_backend backend, std::uint64_t systems,
                                  std::uint64_t atoms, std::uint64_t maximum_atoms,
                                  std::uint64_t maximum_bytes);

/** Sum retained per-system KS correction owners, including replicated tables.
 * maximum_bytes is the aggregate cap needed by equal per-item budget shares.
 * Composite gCP storage is outside this correction-only inventory.
 */
D4ResourceUsage ks_d4_resource_usage(generativeqc_backend backend,
                                     std::span<const std::uint32_t> atom_counts);

/** One bounded D4/gCP pair per item. The aggregate correction cap is the
 * largest combined item charge times the number of equal budget shares. */
R2scan3cCorrectionResourceUsage ks_r2scan3c_resource_usage(
    generativeqc_backend backend, std::span<const std::uint32_t> atom_counts);

}  // namespace generativeqc::dft::dispersion
