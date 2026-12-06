#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "scf/df_compact_ks_packing.hpp"

namespace generativeqc::scf {

/** Persistent value representation, independent of packed derivative weights.
 * Dense permits arbitrary public tensors. SymmetricLower is admitted only
 * for physical integral sources; it stores unit-weight (mu>=nu) pairs with Q
 * contiguous. Geometry/metric/source ownership remains part of the plan token.
 * SymmetricLowerSingle drops raw A and may retain full-rank fitted factors in
 * metric eigen-coordinates; the private response view records their gauge.
 */
enum class DfPairStorage { Dense, SymmetricLower, SymmetricLowerSingle };

/** Internal construction policy, frozen with the value owner. Cholesky is
 * still conditional on full spectral rank and sufficient bounded scratch;
 * Spectral supplies an explicit numerical/control fallback for native callers.
 */
enum class DfMetricWhitening { Automatic, Spectral, Cholesky };

inline bool df_packed_pairs(DfPairStorage storage) noexcept {
  return storage == DfPairStorage::SymmetricLower || storage == DfPairStorage::SymmetricLowerSingle;
}

inline bool df_retains_packed_raw(DfPairStorage storage) noexcept {
  return storage == DfPairStorage::SymmetricLower;
}

/** Requested storage policy before workload/resource selection. */
enum class DfPairStorageRequest { Automatic, Dense, SymmetricLower, SymmetricLowerSingle };

/** Parse the public/diagnostic selector without collapsing auto into a layout.
 * Native explicit constructors never consult this ambient setting.
 */
inline DfPairStorageRequest requested_df_pair_storage_request() {
  const char* value = std::getenv("GENERATIVEQC_DF_VALUE_STORAGE");
  if (!value || std::strcmp(value, "auto") == 0) return DfPairStorageRequest::Automatic;
  if (std::strcmp(value, "dense") == 0) return DfPairStorageRequest::Dense;
  if (std::strcmp(value, "packed") == 0) return DfPairStorageRequest::SymmetricLower;
  if (std::strcmp(value, "packed-single") == 0) return DfPairStorageRequest::SymmetricLowerSingle;
  throw std::invalid_argument(
      "GENERATIVEQC_DF_VALUE_STORAGE must be auto, dense, packed or packed-single");
}

/** Compatibility view for callers that have not yet run the workload planner.
 * Automatic has no selected representation yet and therefore reports dense;
 * executable source-backed plans must retain their resolved layout separately.
 */
inline DfPairStorage requested_df_pair_storage() {
  switch (requested_df_pair_storage_request()) {
    case DfPairStorageRequest::SymmetricLower:
      return DfPairStorage::SymmetricLower;
    case DfPairStorageRequest::SymmetricLowerSingle:
      return DfPairStorage::SymmetricLowerSingle;
    case DfPairStorageRequest::Automatic:
    case DfPairStorageRequest::Dense:
      return DfPairStorage::Dense;
  }
  return DfPairStorage::Dense;
}

/** A lower-pair address cannot be mistaken for mu*nbf+nu. The owning shape
 * validates dimensions before either host or device constructs this offset.
 */
struct DfSymmetricAoPair {
  std::size_t index{};
};

/** Explicit experiment selection; ordinary/public tensor callers stay dense.
 * rank_capacity bounds the optional complete occupied U allocation, not the
 * mathematical rank of accepted input. Higher ranks use bounded projection.
 */
struct DfValueStorageOptions {
  DfPairStorage pairs{DfPairStorage::Dense};
  std::size_t rank_capacity{};
  // Method-owned pure J may retain raw A in the single tensor slot. Admission
  // still requires a full-rank metric; all other cases retain fitted B.
  bool coulomb_only_raw{};
  DfMetricWhitening metric_whitening{DfMetricWhitening::Automatic};
  // Synchronous preparation out-parameter for a caller that owns an exact
  // stationary fallback. A response refusal leaves the candidate unpublished.
  bool* stationary_response_refused{};
  // Permit automatic-budget streamed rank-deficient plans to promote to
  // compressed resident packed storage when live VRAM headroom permits.
  // Explicit user memory caps and explicit storage policies leave this false.
  bool allow_compressed_promotion{};
  // Minimum live VRAM headroom (bytes) kept free beyond the promoted compressed
  // tensor so response gradient allowances are never displaced.
  std::size_t compressed_promotion_headroom_bytes{};
  DfCompactKsPackedRank compact_ks_packed_rank{DfCompactKsPackedRank::Inactive};
  bool* compact_ks_rank_refused{};
};

/** Checked capacities shared by the common planner and native allocator.
 * The first mutable buffer holds either complete U or an auxiliary panel;
 * the other two hold dense compatibility panels. Scratch is reused serially
 * across batch items. Packed raw A is an independent immutable allocation.
 */
struct DfPackedValueCapacity {
  std::size_t pairs{}, tensor_per_system{}, all_tensor_elements{};
  std::size_t projection_elements{}, panel_elements{};
  std::size_t factor_bytes{}, scratch_bytes{};
};

inline DfPackedValueCapacity df_packed_value_capacity(std::size_t batch, std::size_t n,
                                                      std::size_t a, std::size_t rank,
                                                      std::size_t auxiliary_tile,
                                                      bool retain_raw = true) {
  if (!batch || !n || !a || rank > n || !auxiliary_tile || auxiliary_tile > a)
    throw std::invalid_argument("invalid packed DF storage dimensions");
  const auto multiply = [](std::size_t x, std::size_t y) {
    if (y && x > std::numeric_limits<std::size_t>::max() / y)
      throw std::overflow_error("packed DF storage overflows size_t");
    return x * y;
  };
  const auto add = [](std::size_t x, std::size_t y) {
    if (y > std::numeric_limits<std::size_t>::max() - x)
      throw std::overflow_error("packed DF storage overflows size_t");
    return x + y;
  };
  // Divide before multiplying so a representable triangular count is not
  // rejected merely because its unhalved intermediate would overflow.
  const auto successor = add(n, 1);
  DfPackedValueCapacity c;
  c.pairs = n % 2 ? multiply(n, successor / 2) : multiply(n / 2, successor);
  c.tensor_per_system = multiply(c.pairs, a);
  c.all_tensor_elements = multiply(batch, c.tensor_per_system);
  c.panel_elements = multiply(multiply(n, n), auxiliary_tile);
  c.projection_elements = std::max(c.panel_elements, multiply(multiply(n, rank), a));
  c.factor_bytes = multiply(c.all_tensor_elements, sizeof(double));
  c.scratch_bytes =
      multiply(add(c.projection_elements, multiply(2, c.panel_elements)), sizeof(double));
  // The single-factor route regenerates raw response slices from its source.
  (void)add(add(c.factor_bytes, retain_raw ? c.factor_bytes : 0), c.scratch_bytes);
  return c;
}

}  // namespace generativeqc::scf
