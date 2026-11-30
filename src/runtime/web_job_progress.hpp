#pragma once

#include <cstddef>

namespace generativeqc::runtime::web_job_progress {

/** Integer wire values shared with the browser Worker. No native trace or I/O. */
enum class Phase : int {
  Preparation = 1,
  Electronic,
  ScfIteration,
  Forces,
  Geometry,
  Results,
  Vibrations
};

#ifdef __EMSCRIPTEN__
using Receiver = void (*)(Phase, std::size_t) noexcept;
inline thread_local Receiver receiver = nullptr;

/** A Worker owns one synchronous calculation. Restore the previous receiver
 * on every exit, including errors and nested calculations. */
class Capture {
 public:
  explicit Capture(Receiver current) noexcept : previous_(receiver) { receiver = current; }
  ~Capture() { receiver = previous_; }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;

 private:
  Receiver previous_;
};
#endif

inline void report([[maybe_unused]] Phase phase, [[maybe_unused]] std::size_t count = 0) noexcept {
#ifdef __EMSCRIPTEN__
  if (receiver) receiver(phase, count);
#endif
}

}  // namespace generativeqc::runtime::web_job_progress
