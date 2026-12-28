#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#ifndef __EMSCRIPTEN__
#include <condition_variable>
#include <mutex>
#include <thread>
#endif
#include <vector>

namespace generativeqc::f12::detail {

// Deterministic multi-stream ordered-commit parallel pair executor.
// Launches up to `max_workers` persistent threads for a flat list of `n_items` pairs using
// static round-robin assignment (p = w, w + W, ...). Each worker runs its thread-local setup
// (e.g. Scoped*LinalgPlan + per-worker arena + thread_local DdGemmThreadCache non-blocking CUDA
// stream) once, evaluates pair `p` concurrently on GPU, and runs `commit_fn(p, body)` strictly in
// index order p = 0, 1, ..., n_items - 1 so floating-point accumulation into shared energies &
// cotangent buffers is bit-for-bit identical to sequential execution with zero O(n_occ*n_aux*n_ri)
// cotangent replication.
template <typename WorkerFn>
inline void run_ordered_parallel_pairs(std::size_t n_items, std::size_t max_workers,
                                       WorkerFn&& worker_fn) {
  if (n_items == 0) return;
#ifdef __EMSCRIPTEN__
  (void)max_workers;
  auto commit_serial = [](std::size_t, auto&& fn) { fn(); };
  worker_fn(std::size_t{0}, std::size_t{1}, commit_serial);
  return;
#else
  const std::size_t n_workers = std::min(std::max<std::size_t>(1, max_workers), n_items);
  if (n_workers <= 1) {
    auto commit_serial = [](std::size_t, auto&& fn) { fn(); };
    worker_fn(std::size_t{0}, std::size_t{1}, commit_serial);
    return;
  }

  std::mutex mu;
  std::condition_variable cv;
  std::size_t next_commit = 0;
  std::exception_ptr first_err = nullptr;
  bool aborted = false;

  auto commit_ordered = [&](std::size_t item_idx, auto&& commit_body) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return aborted || next_commit == item_idx; });
    if (aborted) return;
    try {
      commit_body();
    } catch (...) {
      if (!first_err) first_err = std::current_exception();
      aborted = true;
      cv.notify_all();
      throw;
    }
    ++next_commit;
    cv.notify_all();
  };

  std::vector<std::thread> threads;
  struct JoinOnExit {
    std::vector<std::thread>& workers;
    std::mutex& mu;
    std::condition_variable& cv;
    bool& aborted;
    bool launching{true};
    ~JoinOnExit() noexcept {
      if (launching) {
        std::lock_guard<std::mutex> lk(mu);
        aborted = true;
        cv.notify_all();
      }
      for (auto& th : workers) {
        if (th.joinable()) th.join();
      }
    }
  } join_guard{threads, mu, cv, aborted};
  threads.reserve(n_workers);
  for (std::size_t w = 0; w < n_workers; ++w) {
    threads.emplace_back([&, w]() {
      try {
        worker_fn(w, n_workers, commit_ordered);
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu);
        if (!first_err) first_err = std::current_exception();
        aborted = true;
        cv.notify_all();
      }
    });
  }
  join_guard.launching = false;
  for (auto& th : threads) th.join();
  if (first_err) std::rethrow_exception(first_err);
#endif
}

}  // namespace generativeqc::f12::detail
