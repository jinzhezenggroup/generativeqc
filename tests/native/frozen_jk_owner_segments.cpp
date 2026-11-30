#include "dft/frozen_jk_owner_segments.hpp"

namespace {
using namespace generativeqc::dft::frozen_jk;

constexpr bool wide_offsets() {
  static_assert(SIZE_MAX > UINT32_MAX);
  std::uint32_t offset{};
  // Last local slots in RKS dddd, UKS dddd and Cartesian UKS ffff.
  return partial_offset(1000, 625 * 16, 111, offset) && offset == 11111 &&
         partial_offset(1000, 625 * 20, 211, offset) && offset == 13711 &&
         partial_offset(0, 10000 * 20, 811, offset) && offset == 200811 &&
         partial_offset(UINT32_MAX - 812, 1, 811, offset) && offset == UINT32_MAX &&
         !partial_offset(UINT32_MAX - 812, 2, 811, offset) &&
         !partial_offset(UINT32_MAX, 1, 0, offset) &&
         !partial_offset(std::size_t{UINT32_MAX} + 1, 0, 0, offset);
}

constexpr bool list_bounds() {
  std::size_t bytes{};
  constexpr auto capacity = 75 * sizeof(std::uint32_t) + 3 * sizeof(OwnerSegment);
  return list_bytes(75, 3, capacity, bytes) && bytes == capacity &&
         !list_bytes(75, 3, capacity - 1, bytes) && !list_bytes(75, 3, 1, bytes) &&
         !list_bytes(75, 76, SIZE_MAX, bytes) &&
         !list_bytes(std::size_t{UINT32_MAX} + 1, 1, SIZE_MAX, bytes) &&
         !list_bytes(SIZE_MAX, SIZE_MAX, SIZE_MAX, bytes);
}

static_assert(wide_offsets(), "frozen J/K run-relative offset was truncated or overflowed");
static_assert(list_bounds(), "frozen J/K list exceeded its count or combined size bound");
}  // namespace

int main() { return wide_offsets() && list_bounds() ? 0 : 1; }
