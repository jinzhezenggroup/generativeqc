#pragma once

#include <cstddef>
#include <string>

#include "runtime/f12_profile.hpp"

namespace generativeqc::f12::detail {

// One marker per successful CUDA amplitude pullback. Observe completed tiles
// on the host without introducing per-tile stream barriers.
struct RhfVjpProfile {
  std::size_t count{}, covered{}, last{};

  void completed(std::size_t n) noexcept {
    ++count;
    covered += n;
    last = n;
  }

  void publish(bool seeded, bool shortened, std::size_t occ, std::size_t virt, std::size_t aux,
               std::size_t original, std::size_t width, bool paired) const {
    if (!F12Profiler::enabled()) return;
    const char* route = !seeded      ? "zero"
                        : !aux       ? "empty"
                        : paired     ? "pair"
                        : shortened  ? "short"
                        : width == 1 ? "single"
                                     : "tiled";
    const auto name = std::string("rhf_vjp_route_") + route + "_o" + std::to_string(occ) + "_v" +
                      std::to_string(virt) + "_q" + std::to_string(aux) + "_orig" +
                      std::to_string(original) + "_w" + std::to_string(width) + "_tiles" +
                      std::to_string(count) + "_covered" + std::to_string(covered) + "_last" +
                      std::to_string(last);
    F12Profiler::instance().record_hierarchical(name.c_str(), 0., 0., false);
  }
};

}  // namespace generativeqc::f12::detail
