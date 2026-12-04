#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace generativeqc::runtime::web_threads {

/** Return the bounded Emscripten pthread worker capacity matching PTHREAD_POOL_SIZE.
 * Non-threaded builds always report 1 so single-threaded WASM and native host
 * resource accounting remain completely unchanged. */
[[nodiscard]] inline unsigned max_web_threads() noexcept {
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  const unsigned hw = std::thread::hardware_concurrency();
  return std::clamp<unsigned>(hw > 0U ? hw : 4U, 2U, 6U);
#else
  return 1U;
#endif
}

#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
inline thread_local bool in_parallel_region = false;

/** RAII guard preventing nested pthread fan-out from exceeding PTHREAD_POOL_SIZE. */
class ParallelGuard {
 public:
  ParallelGuard() noexcept : previous_(in_parallel_region) { in_parallel_region = true; }
  ~ParallelGuard() { in_parallel_region = previous_; }
  ParallelGuard(const ParallelGuard&) = delete;
  ParallelGuard& operator=(const ParallelGuard&) = delete;

 private:
  bool previous_;
};

/** Persistent WASM worker pool.
 *
 * Emscripten returns joined pthreads to `unusedWorkers` asynchronously on the
 * spawning thread's JS event loop. Synchronous C++ calls (such as multi-step
 * SCF, geometry optimization, or 6N vibrational displacements) invoke
 * `run_parallel` many times before returning to JS, so creating and joining
 * fresh `std::thread`s on every loop would exhaust `PTHREAD_POOL_SIZE`.
 * Spawning `max_web_threads() - 1` persistent workers once eliminates pool
 * exhaustion and per-loop thread-creation overhead.
 */
class PersistentPool {
 public:
  static PersistentPool& instance() {
    // Immortal singleton: avoids joining pthreads during JS module teardown.
    static auto* pool = new PersistentPool();
    return *pool;
  }

  template <class Fn>
  void run(unsigned nthreads, Fn&& fn) {
    const unsigned max_n = static_cast<unsigned>(workers_.size()) + 1U;
    const unsigned active = std::min(nthreads, max_n);
    if (active <= 1U || in_parallel_region) {
      fn(0U, 1U);
      return;
    }

    struct Invocation {
      Fn* body;
      std::mutex exc_mutex;
      std::exception_ptr first_exception;
    };
    Invocation inv{&fn, {}, nullptr};
    auto trampoline = [](void* raw, unsigned tid, unsigned total) {
      auto* state = static_cast<Invocation*>(raw);
      ParallelGuard guard;
      try {
        (*state->body)(tid, total);
      } catch (...) {
        std::lock_guard<std::mutex> lock(state->exc_mutex);
        if (!state->first_exception) state->first_exception = std::current_exception();
      }
    };

    {
      std::lock_guard<std::mutex> lock(start_mutex_);
      ctx_ = &inv;
      trampoline_ = trampoline;
      active_threads_ = active;
      remaining_.store(active - 1U, std::memory_order_release);
      ++generation_;
    }
    cv_start_.notify_all();

    trampoline(&inv, 0U, active);

    {
      std::unique_lock<std::mutex> lock(done_mutex_);
      cv_done_.wait(lock, [&] { return remaining_.load(std::memory_order_acquire) == 0U; });
    }
    {
      std::lock_guard<std::mutex> lock(start_mutex_);
      ctx_ = nullptr;
      trampoline_ = nullptr;
      active_threads_ = 0U;
    }
    if (inv.first_exception) std::rethrow_exception(inv.first_exception);
  }

 private:
  PersistentPool() {
    const unsigned total = max_web_threads();
    workers_.reserve(total > 1U ? total - 1U : 0U);
    for (unsigned tid = 1U; tid < total; ++tid) {
      workers_.emplace_back([this, tid] { worker_loop(tid); });
    }
  }

  void worker_loop(unsigned tid) {
    std::uint64_t seen = 0;
    for (;;) {
      void* ctx = nullptr;
      void (*trampoline)(void*, unsigned, unsigned) = nullptr;
      unsigned active = 0;
      {
        std::unique_lock<std::mutex> lock(start_mutex_);
        cv_start_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        active = active_threads_;
        ctx = ctx_;
        trampoline = trampoline_;
      }
      if (tid < active && trampoline) {
        trampoline(ctx, tid, active);
        if (remaining_.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
          std::lock_guard<std::mutex> lock(done_mutex_);
          cv_done_.notify_one();
        }
      }
    }
  }

  std::mutex start_mutex_;
  std::condition_variable cv_start_;
  std::mutex done_mutex_;
  std::condition_variable cv_done_;
  std::uint64_t generation_{0};
  unsigned active_threads_{0};
  void* ctx_{nullptr};
  void (*trampoline_)(void*, unsigned, unsigned){nullptr};
  std::atomic<unsigned> remaining_{0};
  std::vector<std::thread> workers_;
};
#endif

/** Resolve deterministic worker count for an Emscripten pthreads parallel loop. */
[[nodiscard]] inline unsigned worker_count(std::size_t work_items, unsigned cap = 0U) noexcept {
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  if (in_parallel_region || work_items <= 1U) return 1U;
  unsigned limit = max_web_threads();
  if (cap > 0U) limit = std::min(limit, cap);
  return static_cast<unsigned>(std::min<std::size_t>(limit, work_items));
#else
  (void)work_items;
  (void)cap;
  return 1U;
#endif
}

/** Run `fn(tid, nthreads)` on `nthreads` persistent workers (tid=0 on caller,
 * tid=1..n-1 on pooled pthreads), propagating the first exception cleanly. */
template <class Fn>
void run_parallel(unsigned nthreads, Fn&& fn) {
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  PersistentPool::instance().run(nthreads, std::forward<Fn>(fn));
#else
  (void)nthreads;
  fn(0U, 1U);
#endif
}

}  // namespace generativeqc::runtime::web_threads
