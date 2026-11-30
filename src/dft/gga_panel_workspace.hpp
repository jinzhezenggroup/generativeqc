#ifndef GENERATIVEQC_DFT_GGA_PANEL_WORKSPACE_HPP
#define GENERATIVEQC_DFT_GGA_PANEL_WORKSPACE_HPP

#include <cstdint>

namespace generativeqc::dft {

/** Bounded caller-owned storage for the optional GGA matrix contraction.
 * A zero result selects scalar quadrature. Host capacity admission uses the
 * same bound conservatively, without requiring a particular XC program or BLAS.
 */
constexpr std::uint64_t gga_panel_bytes(std::uint64_t aos, std::uint64_t points,
                                        std::uint64_t spins) noexcept {
  constexpr std::uint64_t budget = 8U << 20;
  if (aos < 32 || points < 16 || (spins != 1 && spins != 2) ||
      points > budget / sizeof(double) / spins / aos)
    return 0;
  return sizeof(double) * spins * points * aos;
}

}  // namespace generativeqc::dft

#endif
