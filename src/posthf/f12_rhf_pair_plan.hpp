#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace generativeqc::f12::detail::rhf_aux {

// Only a simultaneous (i,j) and (a,b) exchange leaves an unpacked RHF
// Lambda seed invariant. The general VJP entry point also accepts other
// seeds, so check the actual input on every use, including signed zeros.
inline bool symmetric_doubles(std::span<const double> r, std::size_t o, std::size_t v) {
  if (!o || !v || o > std::numeric_limits<std::size_t>::max() / v) return false;
  const auto ov = o * v;
  if (r.size() / ov != ov || r.size() % ov) return false;
  for (std::size_t i = 0; i < o; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      const auto* ij = r.data() + (i * o + j) * v * v;
      const auto* ji = r.data() + (j * o + i) * v * v;
      for (std::size_t a = 0; a < v; ++a) {
        const std::size_t end = i == j ? a + 1 : v;
        for (std::size_t b = 0; b < end; ++b) {
          const double x = ij[a * v + b];
          if (!std::isfinite(x) ||
              std::bit_cast<std::uint64_t>(x) != std::bit_cast<std::uint64_t>(ji[b * v + a]))
            return false;
        }
      }
    }
  }
  return true;
}

// Specialize only an already admitted short-Q plan. A failed precondition
// for either block length keeps the entire call on the ordinary short path.
template <class Arena, class OldWork, class PairWork>
bool use_pair_q(std::span<const double> doubles, std::size_t o, std::size_t v, std::size_t naux,
                std::size_t width, std::size_t capacity, Arena arena, OldWork original,
                PairWork paired) {
  if (!o || !v || width < 2 || width > naux || !capacity) return false;
  const auto fits = [&](std::size_t q) {
    return arena(o, v, q) <= capacity && paired(o, v, q) < original(o, v, q);
  };
  return fits(width) && (!(naux % width) || fits(naux % width)) && symmetric_doubles(doubles, o, v);
}
}  // namespace generativeqc::f12::detail::rhf_aux
