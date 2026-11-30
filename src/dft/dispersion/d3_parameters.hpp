#pragma once

#include <cstddef>
#include <cstdint>

namespace generativeqc::dft::dispersion {

// Public replay and gradient descriptors count Cartesian values in uint32_t.
inline constexpr std::size_t kD3ReplayAtomLimit = UINT32_MAX / 3u;

/** Shared physical two-body BJ parameters; all distances are in bohr. */
struct D3Parameters {
  double s6{}, s8{}, a1{}, a2{}, s9{};
  // Zero means an unscreened reference path. Positive values are bohr.
  double cn_cutoff{}, pair_cutoff{}, pair_switch_width{};
};

}  // namespace generativeqc::dft::dispersion
