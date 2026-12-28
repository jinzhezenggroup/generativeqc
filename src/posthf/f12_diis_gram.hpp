#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#ifndef __EMSCRIPTEN__
#include <mutex>
#include <thread>
#endif
#include <vector>

#include "core/finite_reductions.hpp"

namespace generativeqc::f12::detail {

inline std::size_t host_lambda_parallel_threads() noexcept {
#ifdef __EMSCRIPTEN__
  return 1;
#else
  static const std::size_t n_threads = []() -> std::size_t {
    if (const char* env = std::getenv("OMP_NUM_THREADS"); env != nullptr && env[0] != '\0') {
      const long parsed = std::strtol(env, nullptr, 10);
      if (parsed >= 1) return std::min<std::size_t>(static_cast<std::size_t>(parsed), 16);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp<std::size_t>(hw == 0 ? 1 : static_cast<std::size_t>(hw), 1, 16);
  }();
  return n_threads;
#endif
}

template <typename Fn>
inline void host_parallel_for_chunks(std::size_t n, std::size_t min_chunk, Fn&& fn) {
  if (n == 0) return;
#ifdef __EMSCRIPTEN__
  fn(std::size_t{0}, n);
#else
  const std::size_t max_t = host_lambda_parallel_threads();
  if (max_t <= 1 || n < 2 * min_chunk) {
    fn(std::size_t{0}, n);
    return;
  }
  const std::size_t n_workers = std::min(max_t, n / min_chunk);
  if (n_workers <= 1) {
    fn(std::size_t{0}, n);
    return;
  }
  const std::size_t chunk = (n + n_workers - 1) / n_workers;
  std::mutex err_mu;
  std::exception_ptr first_err = nullptr;
  std::vector<std::thread> workers;
  struct JoinOnExit {
    std::vector<std::thread>& pool;
    ~JoinOnExit() noexcept {
      for (auto& w : pool) {
        if (w.joinable()) w.join();
      }
    }
  } join_guard{workers};
  workers.reserve(n_workers - 1);
  for (std::size_t t = 1; t < n_workers; ++t) {
    const std::size_t begin = t * chunk;
    if (begin >= n) break;
    const std::size_t end = std::min(n, begin + chunk);
    workers.emplace_back([&, begin, end]() {
      try {
        fn(begin, end);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    });
  }
  try {
    fn(std::size_t{0}, std::min(n, chunk));
  } catch (...) {
    std::lock_guard<std::mutex> lk(err_mu);
    if (!first_err) first_err = std::current_exception();
  }
  for (auto& w : workers) w.join();
  if (first_err) std::rethrow_exception(first_err);
#endif
}

template <typename Fn>
inline double host_parallel_reduce_sum(std::size_t n, std::size_t min_chunk, Fn&& fn) {
  if (n == 0) return 0.0;
#ifdef __EMSCRIPTEN__
  return fn(std::size_t{0}, n);
#else
  const std::size_t max_t = host_lambda_parallel_threads();
  if (max_t <= 1 || n < 2 * min_chunk) {
    return fn(std::size_t{0}, n);
  }
  const std::size_t n_workers = std::min(max_t, n / min_chunk);
  if (n_workers <= 1) {
    return fn(std::size_t{0}, n);
  }
  const std::size_t chunk = (n + n_workers - 1) / n_workers;
  std::vector<double> partials(n_workers, 0.0);
  std::mutex err_mu;
  std::exception_ptr first_err = nullptr;
  std::vector<std::thread> workers;
  struct JoinOnExit {
    std::vector<std::thread>& pool;
    ~JoinOnExit() noexcept {
      for (auto& w : pool) {
        if (w.joinable()) w.join();
      }
    }
  } join_guard{workers};
  workers.reserve(n_workers - 1);
  for (std::size_t t = 1; t < n_workers; ++t) {
    const std::size_t begin = t * chunk;
    if (begin >= n) break;
    const std::size_t end = std::min(n, begin + chunk);
    workers.emplace_back([&, t, begin, end]() {
      try {
        partials[t] = fn(begin, end);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    });
  }
  try {
    partials[0] = fn(std::size_t{0}, std::min(n, chunk));
  } catch (...) {
    std::lock_guard<std::mutex> lk(err_mu);
    if (!first_err) first_err = std::current_exception();
  }
  for (auto& w : workers) w.join();
  if (first_err) std::rethrow_exception(first_err);
  double total = 0.0;
  for (double p : partials) total += p;
  return total;
#endif
}

// The solver owns the error vectors. Keep the unscaled dots so a new
// maximum diagonal, rescaling or regularization cannot affect old pairs.
template <std::size_t MaxCap>
class DiisGramT {
 public:
  static constexpr std::size_t capacity = MaxCap;

  // The primal slides its history. Lambda overwrites a physical slot instead.
  void discard_oldest() {
    if (size_ == 0) throw std::logic_error("empty DIIS history");
    --size_;
    for (std::size_t i = 0; i < size_; ++i) {
      for (std::size_t j = 0; j < size_; ++j) dots_[i][j] = dots_[i + 1][j + 1];
    }
  }

  void update(const std::vector<std::vector<double>>& errors, std::size_t slot) {
    const std::size_t m = errors.size();
    if (m > capacity || slot >= m || !(m == size_ || (m == size_ + 1 && slot == size_))) {
      throw std::logic_error("inconsistent DIIS slot");
    }
    const auto& current = errors[slot];
    const std::size_t dim = current.size();
    for (std::size_t i = 0; i < m; ++i) {
      if (errors[i].size() != dim) throw std::logic_error("inconsistent DIIS dimension");
    }
    constexpr std::size_t kMinChunk = 32768;
    const std::size_t max_t = host_lambda_parallel_threads();
    if (max_t <= 1 || dim < 2 * kMinChunk) {
      for (std::size_t i = 0; i < m; ++i) {
        const double* other = errors[i].data();
        const double* cur = current.data();
        double dot = 0.0;
        for (std::size_t k = 0; k < dim; ++k) dot += other[k] * cur[k];
        dots_[i][slot] = dots_[slot][i] = dot;
      }
    } else {
      // Single thread-team pass computing all m dot products simultaneously to maximize L2 reuse
      // of `current` and eliminate per-vector thread launch overhead.
      const std::size_t n_workers = std::min(max_t, dim / kMinChunk);
      const std::size_t chunk = (dim + n_workers - 1) / n_workers;
      std::vector<double> partials(n_workers * m, 0.0);
      auto work = [&](std::size_t tid, std::size_t begin, std::size_t end) {
        const double* cur = current.data();
        double* out = partials.data() + tid * m;
        for (std::size_t i = 0; i < m; ++i) {
          const double* other = errors[i].data();
          double acc = 0.0;
          for (std::size_t k = begin; k < end; ++k) acc += other[k] * cur[k];
          out[i] = acc;
        }
      };
#ifndef __EMSCRIPTEN__
      std::mutex err_mu;
      std::exception_ptr first_err = nullptr;
      std::vector<std::thread> workers;
      struct JoinOnExit {
        std::vector<std::thread>& pool;
        ~JoinOnExit() noexcept {
          for (auto& w : pool) {
            if (w.joinable()) w.join();
          }
        }
      } join_guard{workers};
      workers.reserve(n_workers - 1);
      for (std::size_t t = 1; t < n_workers; ++t) {
        const std::size_t begin = t * chunk;
        if (begin >= dim) break;
        const std::size_t end = std::min(dim, begin + chunk);
        workers.emplace_back([&, t, begin, end]() {
          try {
            work(t, begin, end);
          } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
          }
        });
      }
      try {
        work(0, 0, std::min(dim, chunk));
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
      for (auto& w : workers) w.join();
      if (first_err) std::rethrow_exception(first_err);
#else
      work(0, 0, dim);
#endif
      for (std::size_t i = 0; i < m; ++i) {
        double dot = 0.0;
        for (std::size_t t = 0; t < n_workers; ++t) dot += partials[t * m + i];
        dots_[i][slot] = dots_[slot][i] = dot;
      }
    }
    size_ = m;
  }

  double fill_augmented(std::vector<double>& matrix) const {
    const auto dim = size_ + 1;
    if (matrix.size() != dim * dim) throw std::logic_error("inconsistent DIIS system");
    double max_diag = 0.0;
    for (std::size_t i = 0; i < size_; ++i) {
      for (std::size_t j = 0; j < size_; ++j) {
        const double entry = dots_[i][j];
        if (!std::isfinite(entry)) {
          // Signal non-finite Gram entries via NaN so DIIS callers can trim history or fall back
          // cleanly to GMRES / pure FP64 instead of aborting the outer solver.
          return std::numeric_limits<double>::quiet_NaN();
        }
        matrix[i * dim + j] = entry;
      }
      if (!core::update_finite_max_abs(max_diag, dots_[i][i])) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      matrix[i * dim + size_] = matrix[size_ * dim + i] = -1.0;
    }
    matrix.back() = 0.0;
    return max_diag;
  }

 private:
  std::size_t size_{};
  std::array<std::array<double, capacity>, capacity> dots_{};
};

using DiisGram = DiisGramT<8>;
using LambdaIrDiisGram = DiisGramT<14>;

// Solve the Pulay DIIS system with optional ill-conditioning guard: when `guarded` is true (or
// weights explode with sum(|w_p|) > max_weight_l1), adds a tiny Tikhonov diagonal ridge and
// progressively trims the oldest history vector until a well-conditioned extrapolation is found.
// Preserves the exact unregularized Pulay DIIS path on well-conditioned normal steps.
template <std::size_t MaxCap, typename LinearSolver>
inline bool solve_guarded_pulay_diis(DiisGramT<MaxCap>& gram,
                                     std::vector<std::vector<double>>& diis_vecs,
                                     std::vector<std::vector<double>>& diis_errs, bool guarded,
                                     LinearSolver&& solve_fn, std::vector<double>& weights_out,
                                     double max_weight_l1 = 10.0) {
  weights_out.clear();
  while (diis_vecs.size() >= 2) {
    const std::size_t m = diis_vecs.size();
    const std::size_t dim = m + 1;
    std::vector<double> bmat(dim * dim, 0.0);
    std::vector<double> rhs(dim, 0.0);
    const double max_diag = gram.fill_augmented(bmat);
    if (std::isfinite(max_diag)) {
      const double scale = max_diag > 1.0e-30 ? (1.0 / max_diag) : 1.0;
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = 0; q < m; ++q) bmat[p * dim + q] *= scale;
        if (guarded) bmat[p * dim + p] += 1.0e-12;
      }
      rhs[m] = -1.0;
      if (solve_fn(bmat, rhs, dim)) {
        double w_l1 = 0.0;
        bool all_finite = true;
        for (std::size_t p = 0; p < m; ++p) {
          if (!std::isfinite(rhs[p])) {
            all_finite = false;
            break;
          }
          w_l1 += std::abs(rhs[p]);
        }
        if (all_finite && (!guarded || w_l1 <= max_weight_l1)) {
          weights_out.assign(rhs.begin(), rhs.begin() + static_cast<std::ptrdiff_t>(m));
          return true;
        }
      }
    }
    if (!guarded) return false;
    gram.discard_oldest();
    diis_vecs.erase(diis_vecs.begin());
    diis_errs.erase(diis_errs.begin());
  }
  return false;
}

}  // namespace generativeqc::f12::detail
