#ifndef GENERATIVEQC_INTEGRALS_ECP_WORKERS_HPP
#define GENERATIVEQC_INTEGRALS_ECP_WORKERS_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
#include "runtime/web_threads.hpp"
#endif

namespace generativeqc::integrals::detail {

/** Deterministic fixed-stride interleaved partition of [0, total) across nthreads workers (#3531).
 *
 * Thread `tid` owns ascending indices `tid, tid + nthreads, ... < total`, balancing
 * radial layers whose ECP potentials decay monotonically with radius while preserving
 * independent per-thread accumulators and deterministic ascending-`tid` reduction.
 */
struct StridedRadialPartition {
  std::size_t start{0};
  std::size_t end{0};
  std::size_t step{1};

  [[nodiscard]] bool empty() const noexcept { return start >= end || step == 0; }
};

[[nodiscard]] inline StridedRadialPartition strided_radial_partition(std::size_t total,
                                                                     unsigned nthreads,
                                                                     unsigned tid) noexcept {
  if (nthreads == 0 || tid >= nthreads || static_cast<std::size_t>(tid) >= total) {
    return {total, total, 1U};
  }
  return {static_cast<std::size_t>(tid), total, static_cast<std::size_t>(nthreads)};
}

/** Resolve a bounded deterministic worker count for CPU ECP radial quadrature. */
[[nodiscard]] inline unsigned resolve_ecp_worker_count(std::size_t radial_points,
                                                       unsigned requested = 0U) noexcept {
  if (radial_points <= 1) {
    return 1U;
  }
  unsigned count = requested;
  if (count == 0U) {
    const unsigned hw = std::thread::hardware_concurrency();
    count = hw > 0U ? std::min<unsigned>(hw, 8U) : 1U;
  }
  return static_cast<unsigned>(std::min<std::size_t>(std::max<unsigned>(count, 1U), radial_points));
}

/** Execute `fn(tid, cancelled)` across `nthreads` workers, propagating the first exception. */
template <class Fn>
void run_ecp_workers(unsigned nthreads, Fn&& fn) {
  if (nthreads <= 1U) {
    std::atomic<bool> cancelled{false};
    fn(0U, cancelled);
    return;
  }
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  std::atomic<bool> cancelled{false};
  const unsigned active = runtime::web_threads::worker_count(nthreads);
  runtime::web_threads::run_parallel(active, [&](unsigned tid, unsigned) {
    try {
      fn(tid, cancelled);
    } catch (...) {
      cancelled.store(true, std::memory_order_release);
      throw;
    }
  });
#else
  std::atomic<bool> cancelled{false};
  std::mutex exc_mutex;
  std::exception_ptr first_exception;
  auto invoke = [&](unsigned tid) {
    try {
      fn(tid, cancelled);
    } catch (...) {
      cancelled.store(true, std::memory_order_release);
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exception) {
        first_exception = std::current_exception();
      }
    }
  };
  std::vector<std::thread> workers;
  workers.reserve(nthreads - 1U);
  try {
    for (unsigned tid = 1U; tid < nthreads; ++tid) {
      workers.emplace_back(invoke, tid);
    }
  } catch (...) {
    cancelled.store(true, std::memory_order_release);
    for (auto& worker : workers) {
      worker.join();
    }
    throw;
  }
  invoke(0U);
  for (auto& worker : workers) {
    worker.join();
  }
  if (first_exception) {
    std::rethrow_exception(first_exception);
  }
#endif
}

}  // namespace generativeqc::integrals::detail

#endif  // GENERATIVEQC_INTEGRALS_ECP_WORKERS_HPP
