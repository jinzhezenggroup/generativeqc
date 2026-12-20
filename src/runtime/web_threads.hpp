#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

#if !defined(__EMSCRIPTEN__)
#include "runtime/resource_ledger.hpp"
#if !defined(_WIN32)
#include <unistd.h>
#endif
#endif

// Enable the persistent host worker pool on all native platforms as well as
// Emscripten pthreads builds; only single-threaded Emscripten stays serial.
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
#define GENERATIVEQC_HAS_HOST_THREAD_POOL 1
#else
#define GENERATIVEQC_HAS_HOST_THREAD_POOL 0
#endif

namespace generativeqc::runtime::web_threads {

namespace detail {
#if !defined(__EMSCRIPTEN__)
[[nodiscard]] inline unsigned parse_positive_thread_env(const char* name) noexcept {
  const char* raw = std::getenv(name);
  if (!raw || !*raw) return 0U;
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(raw, &end, 10);
  if (end == raw || !end || *end != '\0' || parsed == 0UL) return 0U;
  return static_cast<unsigned>(std::min<unsigned long>(parsed, 64UL));
}
#endif
}  // namespace detail

/** Return the bounded host worker pool capacity.
 *
 * - Native hosts honor ``GENERATIVEQC_NUM_THREADS`` then ``OMP_NUM_THREADS``
 *   (clamped to [1, 64]), defaulting to ``clamp(hardware_concurrency, 1, 16)``
 *   so per-thread scratch stays bounded on many-core nodes.
 * - Emscripten pthreads builds clamp to [2, 12] to match ``PTHREAD_POOL_SIZE``.
 * - Single-threaded Emscripten builds report 1.
 */
[[nodiscard]] inline unsigned max_web_threads() noexcept {
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  const unsigned hw = std::thread::hardware_concurrency();
  return std::clamp<unsigned>(hw > 0U ? hw : 4U, 2U, 12U);
#elif !defined(__EMSCRIPTEN__)
  if (const unsigned explicit_threads =
          detail::parse_positive_thread_env("GENERATIVEQC_NUM_THREADS"))
    return explicit_threads;
  if (const unsigned omp_threads = detail::parse_positive_thread_env("OMP_NUM_THREADS"))
    return omp_threads;
  const unsigned hw = std::thread::hardware_concurrency();
  return std::clamp<unsigned>(hw > 0U ? hw : 4U, 1U, 16U);
#else
  return 1U;
#endif
}

inline thread_local bool in_parallel_region = false;

#if GENERATIVEQC_HAS_HOST_THREAD_POOL
/** RAII guard preventing nested pool fan-out and oversubscription. */
class ParallelGuard {
 public:
  ParallelGuard() noexcept : previous_(in_parallel_region) { in_parallel_region = true; }
  ~ParallelGuard() { in_parallel_region = previous_; }
  ParallelGuard(const ParallelGuard&) = delete;
  ParallelGuard& operator=(const ParallelGuard&) = delete;

 private:
  bool previous_;
};

/** Persistent host worker pool shared by native CPU builds and WASM pthreads.
 *
 * Workers are spawned lazily up to the largest requested concurrency so
 * single-threaded runs (``GENERATIVEQC_NUM_THREADS=1``) spawn zero background
 * threads. Concurrent outer callers (e.g., multi-system batch workers or
 * multi-threaded Python callers) acquire ``busy_`` non-blockingly and fall back
 * to serial execution on their own thread when the pool is already active,
 * preventing deadlocks, data races, and thread oversubscription.
 */
class PersistentPool {
 public:
  static PersistentPool& instance() {
    // Immortal singleton avoids joining threads during shared-library / WASM
    // teardown after static destructors begin running.
    static auto* pool = new PersistentPool();
    return *pool;
  }

  [[nodiscard]] static bool is_busy() noexcept {
    const auto& pool = instance();
    if (pool.forked_from_owner()) return false;
    return pool.busy_.load(std::memory_order_acquire);
  }

  template <class Fn>
  void run(unsigned nthreads, Fn&& fn) {
    // POSIX fork() drops worker threads while leaving parent mutexes and busy_
    // in arbitrary states. Fall back to serial execution in a forked child
    // before touching any shared synchronization primitive.
    if (forked_from_owner()) {
      fn(0U, 1U);
      return;
    }
    const unsigned cap = max_web_threads();
    const unsigned active = std::min(nthreads, cap);
    if (active <= 1U || in_parallel_region || busy_.exchange(true, std::memory_order_acq_rel)) {
      fn(0U, 1U);
      return;
    }

    struct BusyGuard {
      std::atomic<bool>& flag;
      ~BusyGuard() { flag.store(false, std::memory_order_release); }
    } busy_guard{busy_};

    struct Invocation {
      std::remove_reference_t<Fn>* body;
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

    unsigned dispatched = active;
    {
      std::lock_guard<std::mutex> lock(start_mutex_);
      ensure_workers_locked(active);
      dispatched = std::min(active, static_cast<unsigned>(workers_.size()) + 1U);
      if (dispatched > 1U) {
        ctx_ = &inv;
        trampoline_ = trampoline;
        active_threads_ = dispatched;
        remaining_.store(dispatched - 1U, std::memory_order_release);
        ++generation_;
      }
    }
    if (dispatched <= 1U) {
      fn(0U, 1U);
      return;
    }
    cv_start_.notify_all();

    trampoline(&inv, 0U, dispatched);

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
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
  PersistentPool() : owner_pid_(static_cast<std::int64_t>(::getpid())) {}

  [[nodiscard]] bool forked_from_owner() const noexcept {
    return static_cast<std::int64_t>(::getpid()) != owner_pid_;
  }
#else
  PersistentPool() = default;

  [[nodiscard]] static bool forked_from_owner() noexcept { return false; }
#endif

  void ensure_workers_locked(unsigned total) {
    const unsigned target_workers = total > 1U ? total - 1U : 0U;
    while (workers_.size() < target_workers) {
      const unsigned tid = static_cast<unsigned>(workers_.size()) + 1U;
      try {
        workers_.emplace_back([this, tid] { worker_loop(tid); });
      } catch (const std::system_error&) {
        break;
      }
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

  std::atomic<bool> busy_{false};
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
  std::int64_t owner_pid_{0};
#endif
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

/** Resolve deterministic worker count for a host parallel loop. */
[[nodiscard]] inline unsigned worker_count(std::size_t work_items, unsigned cap = 0U) noexcept {
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  if (in_parallel_region || work_items <= 1U || PersistentPool::is_busy()) return 1U;
  unsigned limit = max_web_threads();
#if !defined(__EMSCRIPTEN__)
  const unsigned resource_cap = runtime::resource_cpu_worker_limit();
  if (resource_cap > 0U) limit = std::min(limit, resource_cap);
#endif
  if (cap > 0U) limit = std::min(limit, cap);
  return static_cast<unsigned>(std::min<std::size_t>(limit, work_items));
#else
  (void)work_items;
  (void)cap;
  return 1U;
#endif
}

/** Run `fn(tid, nthreads)` on `nthreads` persistent workers (tid=0 on caller,
 * tid=1..n-1 on pooled workers), propagating the first exception cleanly. */
template <class Fn>
void run_parallel(unsigned nthreads, Fn&& fn) {
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  PersistentPool::instance().run(nthreads, std::forward<Fn>(fn));
#else
  (void)nthreads;
  fn(0U, 1U);
#endif
}

}  // namespace generativeqc::runtime::web_threads
