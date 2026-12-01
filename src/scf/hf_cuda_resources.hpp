#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace generativeqc::scf {

/** Declared capacities from the topology-aware CUDA allocator and ECP owners.
 * This metadata-only shape neither constructs a provider nor admits execution.
 * Host staging is the allocator's second output, not a measured live peak.
 */
struct CudaHfResourceShape {
  std::uint64_t atoms, orbital_aos, cartesian_aos, shells, primitives, spins;
  std::uint64_t arena, host_staging, ecp_workspace;
};

namespace cuda_hf_capacity {
inline std::uint64_t sum(std::initializer_list<std::uint64_t> values) {
  constexpr auto maximum = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  std::uint64_t result = 0;
  for (const auto value : values) {
    if (value > maximum - result) throw std::overflow_error("CUDA HF capacity sum overflows");
    result += value;
  }
  return result;
}

inline std::uint64_t product(std::uint64_t first, std::uint64_t second) {
  constexpr auto maximum = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (first > maximum || second > maximum || (second && first > maximum / second))
    throw std::overflow_error("CUDA HF capacity product overflows");
  return first * second;
}
}  // namespace cuda_hf_capacity

/** Arena, retained host bound and ECP scratch for one direct-HF bucket.
 * Four staging copies cover growth, HostBatch packing, cached topology and a
 * cold retry retained beside a warm bucket. Pair-squared metadata bounds the
 * existing PSSS route; this is unchanged conservative capacity, not allocation
 * accounting. Every intermediate belongs to the planner's signed-int64 domain.
 */
inline std::array<std::uint64_t, 3> cuda_hf_item_resources(const CudaHfResourceShape& shape) {
  using namespace cuda_hf_capacity;
  for (const auto value :
       {shape.atoms, shape.orbital_aos, shape.cartesian_aos, shape.shells, shape.primitives,
        shape.spins, shape.arena, shape.host_staging, shape.ecp_workspace})
    product(value, 1);
  if (!shape.atoms || !shape.orbital_aos || shape.cartesian_aos < shape.orbital_aos ||
      !shape.shells || shape.primitives < shape.shells || (shape.spins != 1 && shape.spins != 2))
    throw std::invalid_argument("invalid CUDA HF resource shape");
  const auto pairs = product(shape.shells, sum({shape.shells, 1})) / 2;
  const auto metadata =
      product(2048, sum({1, shape.atoms, shape.shells, shape.primitives, shape.orbital_aos,
                         shape.cartesian_aos, pairs, product(pairs, pairs)}));
  const auto matrices =
      product(product(512, shape.spins), product(shape.orbital_aos, shape.orbital_aos));
  const auto host = sum({product(4, shape.host_staging), metadata, matrices,
                         product(384, shape.atoms), shape.ecp_workspace});
  return {shape.arena, host, shape.ecp_workspace};
}

/** Compose retained arenas/host storage and one serialized numerical retry.
 * Preserve max(arena) + max(ECP), even when their maxima belong to different
 * items. Replacing it with max(arena + ECP) silently tightens the old contract.
 * Appending validates all aggregate peaks before changing any fleet state.
 */
class CudaHfFleetResources {
 public:
  std::array<std::uint64_t, 3> append(const CudaHfResourceShape& shape, std::uint64_t copies = 1) {
    using namespace cuda_hf_capacity;
    if (!copies) throw std::invalid_argument("CUDA HF fleet repetition must be positive");
    const auto item = cuda_hf_item_resources(shape);
    const auto resident = sum({inventory_[0], product(copies, item[0])});
    const auto host = sum({inventory_[3], product(copies, item[1])});
    const auto arena = std::max(maximum_arena_, item[0]);
    const auto ecp = std::max(maximum_ecp_, item[2]);
    const auto retry = sum({arena, ecp});
    const auto peak = sum({resident, retry});
    inventory_ = {resident, retry, peak, host};
    maximum_arena_ = arena;
    maximum_ecp_ = ecp;
    return item;
  }

  /** Retained device, serialized retry, complete device peak, retained host. */
  std::array<std::uint64_t, 4> inventory() const noexcept { return inventory_; }

 private:
  std::array<std::uint64_t, 4> inventory_{};
  std::uint64_t maximum_arena_ = 0;
  std::uint64_t maximum_ecp_ = 0;
};

/** Checked capacities for a single cold Direct-HF attempt. A provider
 * allowance is a separate admission input, never measured numeric allocation.
 */
struct CudaDirectHfResourceShape {
  std::uint64_t orbital_aos, spins_in_bucket;
  std::uint64_t packed_host, arena_device;
  std::uint64_t solver_host, solver_device;
  std::uint64_t probe_host, probe_device;
  std::uint64_t retained_provider_allowance, probe_provider_allowance;
  std::uint64_t force_publication_host{};
  std::uint64_t transient_host{}, transient_device{};
};

struct CudaDirectHfCapacity {
  std::uint64_t resident_host{}, resident_device{}, resident_allowance{};
  std::uint64_t retry_host{}, retry_device{}, host_peak{}, device_peak{};
};

/** A fleet keeps its resident owners while at most one retry is constructing.
 * The retry may probe an eigensolver before allocating the new arena; those
 * capacities are mutually exclusive inside the retry, not across the fleet.
 */
class CudaDirectHfFleetResources {
 public:
  /** A standalone cold retry must not add a retained fleet owner. */
  enum class Lifetime { RetainedBucket, SerializedRetry };

  void append(const CudaDirectHfResourceShape& shape,
              Lifetime lifetime = Lifetime::RetainedBucket) {
    using namespace cuda_hf_capacity;
    if (!shape.orbital_aos || !shape.spins_in_bucket || !shape.arena_device)
      throw std::invalid_argument("invalid Direct CUDA HF owner capacity");
    const auto matrix_elements =
        product(shape.spins_in_bucket, product(shape.orbital_aos, shape.orbital_aos));
    // As in the physical-reference planner, cover overlapping packed copies
    // and public/warm matrix staging without assuming a retained n^4 list.
    const auto host = sum({product(4, shape.packed_host), product(512, matrix_elements), 8ULL << 20,
                           shape.solver_host, shape.force_publication_host});
    const auto retained_device = sum({shape.arena_device, shape.solver_device});
    const auto attempt_device =
        std::max(sum({retained_device, shape.retained_provider_allowance, shape.transient_device}),
                 sum({shape.probe_device, shape.probe_provider_allowance}));
    const auto attempt_host =
        std::max(sum({host, shape.transient_host}), sum({shape.packed_host, shape.probe_host}));
    auto staged = inventory_;
    if (lifetime == Lifetime::RetainedBucket) {
      staged.resident_device = sum({staged.resident_device, retained_device});
      staged.resident_host = sum({staged.resident_host, host});
      staged.resident_allowance =
          sum({staged.resident_allowance, shape.retained_provider_allowance});
    }
    staged.retry_device = std::max(staged.retry_device, attempt_device);
    staged.retry_host = std::max(staged.retry_host, attempt_host);
    staged.device_peak =
        sum({staged.resident_device, staged.resident_allowance, staged.retry_device});
    staged.host_peak = sum({staged.resident_host, staged.retry_host});
    inventory_ = staged;
  }

  CudaDirectHfCapacity inventory() const noexcept { return inventory_; }

 private:
  CudaDirectHfCapacity inventory_{};
};
}  // namespace generativeqc::scf
