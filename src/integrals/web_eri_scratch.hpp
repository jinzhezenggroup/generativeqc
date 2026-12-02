#pragma once

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <span>

namespace generativeqc::integrals::web_eri_scratch {

// Module.eriScratch is owned by the Worker. Resolve the heap view on every
// transfer: linear-memory growth can detach earlier JS views.
EM_JS(int, transfer, (int operation, double* data, unsigned bytes, unsigned offset), {
  var scratch = Module['eriScratch'];
  if (!scratch) return 0;
  if (operation < 2) return scratch.lease(Object.is(operation, 0));
  return scratch.transfer(Object.is(operation, 2), HEAPU8.subarray(data, data + bytes), offset);
});

/** Job-local FP64 prefix of the shell stream's RAM-cache misses. Read and
 * write in multi-quartet chunks, and expose only complete quartets to J/K.
 * The OPFS handle is optional; an I/O failure never changes the integral sum.
 */
class Blocks {
 public:
  static constexpr std::size_t buffer_bytes = 1U << 20;
  static constexpr std::size_t file_bytes = 512U << 20;

  ~Blocks() {
    if (leased_) transfer(1, nullptr, 0, 0);
  }
  Blocks() = default;
  Blocks(const Blocks&) = delete;
  Blocks& operator=(const Blocks&) = delete;

  std::size_t resident_bytes() const noexcept { return buffer_ ? buffer_bytes : 0; }

  void restart_write() noexcept {
    // A previous cold visit may have thrown before publishing its cache.
    begin_ = end_ = written_ = loaded_ = 0;
    full_ = false;
  }

  std::span<double> append(std::size_t count) noexcept {
    if (!attempted_) {
      attempted_ = true;
      leased_ = transfer(0, nullptr, 0, 0);
      if (leased_) buffer_.reset(new (std::nothrow) double[buffer_values]);
    }
    if (!buffer_ || failed_ || full_) return {};
    if (count > file_values - written_ - end_) {
      full_ = true;
      return {};
    }
    if (count > buffer_values - end_ && !flush()) return {};
    auto* first = buffer_.get() + end_;
    end_ += count;
    return {first, count};
  }

  void finish_write() noexcept {
    if (buffer_ && !failed_) flush();
  }

  void rewind_read() noexcept { begin_ = end_ = loaded_ = 0; }

  std::span<const double> take(std::size_t count) noexcept {
    if (!written_ || failed_) return {};
    if (count > end_ - begin_) {
      const auto remaining = end_ - begin_;
      const auto incoming = std::min(buffer_values - remaining, written_ - loaded_);
      if (remaining + incoming < count) {
        // A valid prefix ends at a quartet boundary. Never resume past it.
        begin_ = end_ = 0;
        loaded_ = written_;
        return {};
      }
      if (remaining)
        std::memmove(buffer_.get(), buffer_.get() + begin_, remaining * sizeof(double));
      if (!transfer(2, buffer_.get() + remaining, incoming * sizeof(double),
                    loaded_ * sizeof(double))) {
        failed_ = true;
        return {};
      }
      loaded_ += incoming;
      begin_ = 0;
      end_ = remaining + incoming;
    }
    const auto* first = buffer_.get() + begin_;
    begin_ += count;
    return {first, count};
  }

 private:
  static constexpr std::size_t buffer_values = buffer_bytes / sizeof(double);
  static constexpr std::size_t file_values = file_bytes / sizeof(double);

  bool flush() noexcept {
    if (!end_) return true;
    if (!transfer(3, buffer_.get(), end_ * sizeof(double), written_ * sizeof(double))) {
      failed_ = true;
      return false;
    }
    written_ += end_;
    end_ = 0;
    return true;
  }

  std::unique_ptr<double[]> buffer_;
  std::size_t begin_{}, end_{}, written_{}, loaded_{};
  bool attempted_{}, leased_{}, full_{}, failed_{};
};

}  // namespace generativeqc::integrals::web_eri_scratch
#endif
