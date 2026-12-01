#pragma once

#include <cstddef>
#include <new>
#include <optional>
#include <type_traits>

namespace generativeqc::dft {

/** Optional per-solve AO reuse. A refused lease or allocation failure keeps
 * the streamed path; malformed quotes and other provider errors still propagate. */
template <class Quote, class FitsHost, class Prepare>
std::optional<std::invoke_result_t<Prepare&>> try_rks_ao_cache(bool supported,
                                                               std::size_t allowance, Quote&& quote,
                                                               FitsHost&& fits_host,
                                                               Prepare&& prepare) {
  if (!supported || !allowance) return std::nullopt;
  const auto bytes = quote();
  if (bytes > allowance || !fits_host(bytes)) return std::nullopt;
  try {
    return prepare();
  } catch (const std::bad_alloc&) {
    return std::nullopt;
  }
}

}  // namespace generativeqc::dft
