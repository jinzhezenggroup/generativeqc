#pragma once

#include <cstdint>

namespace generativeqc::runtime {

/** Check whether required and optional seed bytes fit without overflowing. */
inline bool precision_seed_lease_bytes_fit(std::uint64_t required_bytes,
                                           std::uint64_t optional_bytes,
                                           std::uint64_t maximum_bytes) noexcept {
  return required_bytes <= maximum_bytes && optional_bytes <= maximum_bytes - required_bytes;
}

}  // namespace generativeqc::runtime
