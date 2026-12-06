#pragma once

#include <cstddef>

namespace generativeqc::scf {

// These are metric ranks, independent of the occupied projection rank.
enum class DfCompactKsPackedRank { Inactive, Full, Deficient };

constexpr bool compact_ks_packing_rank_admitted(DfCompactKsPackedRank requested,
                                                bool response_valid, bool full_rank) noexcept {
  return requested != DfCompactKsPackedRank::Inactive && response_valid &&
         full_rank == (requested == DfCompactKsPackedRank::Full);
}

constexpr bool compact_ks_packing_quote(std::size_t available, std::size_t reserve,
                                        std::size_t primary, std::size_t correction) noexcept {
  return reserve <= available && primary <= available - reserve &&
         correction <= available - reserve - primary;
}

}  // namespace generativeqc::scf
