#pragma once

#include <cstddef>
#include <cstdint>

namespace generativeqc::dft::frozen_jk {

struct OwnerSegment {
  std::uint32_t owner, begin, end;
};
static_assert(alignof(OwnerSegment) == alignof(std::uint32_t));

// Device references address FP64 values relative to the current projection run.
// Check before narrowing even when the individual shell's local slot fits.
constexpr bool partial_offset(std::size_t group, std::size_t fields, std::size_t local,
                              std::uint32_t& offset) {
  if (group > UINT32_MAX || fields > UINT32_MAX - group || local > UINT32_MAX - group - fields)
    return false;
  offset = static_cast<std::uint32_t>(group + fields + local);
  return true;
}

// Both lists use uint32 indices. The byte bound covers their simultaneous
// storage and is checked before allocating or converting counts to uint32.
constexpr bool list_bytes(std::size_t entries, std::size_t segments, std::size_t capacity,
                          std::size_t& bytes) {
  if (entries > UINT32_MAX || segments > entries || entries > capacity / sizeof(std::uint32_t))
    return false;
  const auto entry_bytes = entries * sizeof(std::uint32_t);
  if (segments > (capacity - entry_bytes) / sizeof(OwnerSegment)) return false;
  bytes = entry_bytes + segments * sizeof(OwnerSegment);
  return true;
}

}  // namespace generativeqc::dft::frozen_jk
