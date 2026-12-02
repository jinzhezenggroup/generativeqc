#pragma once

#include <initializer_list>
#include <span>
#include <utility>

#include "core/types.hpp"
#include "scf/reference/linalg.hpp"

namespace generativeqc::scf::orbital_preview {

#ifdef __EMSCRIPTEN__
/** Optional synchronous sink installed by the browser bridge for one calculation.
 * Builders use the final physical Fock, not a DIIS extrapolation. Preview failure
 * does not change the status, energy, or convergence of the scientific endpoint. */
class Capture {
 public:
  using Consume = void (*)(const core::System&, std::span<const std::size_t>,
                           std::span<reference::EigenResult>);
  explicit Capture(Consume consume) : previous_(std::exchange(current, consume)) {}
  ~Capture() { current = previous_; }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;

  static inline thread_local Consume current{};

 private:
  Consume previous_;
};
#endif

template <class Build>
void record(const core::System& system, std::initializer_list<std::size_t> occupied,
            Build build) noexcept {
#ifdef __EMSCRIPTEN__
  if (Capture::current) {
    try {
      auto orbitals = build();
      Capture::current(system, {occupied.begin(), occupied.size()}, orbitals);
    } catch (...) {
      // A preview is optional; the browser reports missing orbital data.
    }
  }
#else
  (void)system;
  (void)occupied;
  (void)build;
#endif
}

}  // namespace generativeqc::scf::orbital_preview
