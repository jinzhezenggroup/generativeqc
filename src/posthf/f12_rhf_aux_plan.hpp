#pragma once

#include <cstddef>

namespace generativeqc::f12::detail::rhf_aux {

// Zero keeps the original kernel. The checked runtime work functions are
// affine in tile width, with nonnegative coefficients. Try the widest
// admissible alternative first, including non-power-of-two short tails.
template <class Arena, class OriginalWork, class AlternateWork>
std::size_t shorter_tile(std::size_t o, std::size_t v, std::size_t naux, std::size_t width,
                         std::size_t capacity, Arena arena, OriginalWork original,
                         AlternateWork alternate) {
  if (width < 2 || width > naux || !o || !v) return 0;
  const auto total = [&](auto work, std::size_t q) {
    const auto tail = naux % q;
    return static_cast<long double>(naux / q) * work(o, v, q) + (tail ? work(o, v, tail) : 0);
  };
  for (std::size_t q = width; q > 1; q /= 2) {
    if (arena(o, v, q) > capacity) continue;
    if (naux % q && arena(o, v, naux % q) > capacity) continue;
    // A smaller auxiliary width can double launches and both adjoint
    // accumulations. Require at least a quarter less contraction work in
    // that case. Keep the original path for a further split: its launch
    // and accumulation costs are not bounded by this two-way rule.
    const long double baseline = total(original, width);
    const long double candidate = total(alternate, q);
    if (!(candidate < baseline)) return 0;
    if (q == width) return q;
    const auto blocks = [naux](std::size_t w) { return 1 + (naux - 1) / w; };
    const auto before = blocks(width);
    if (blocks(q) - before > before) return 0;
    return 4 * candidate <= 3 * baseline ? q : 0;
  }
  return 0;
}

}  // namespace generativeqc::f12::detail::rhf_aux
