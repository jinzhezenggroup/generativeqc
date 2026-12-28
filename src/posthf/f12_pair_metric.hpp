#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <vector>

#include "runtime/f12_profile.hpp"

namespace generativeqc::f12::detail {

// During one RHF pair sweep the two metric matrices and all fit slices are
// immutable. Only their dense NN products are independent of the left orbital.
// No generated scratch address, selector, seed or previous sweep is a cache key.
class PairMetricProducts {
  struct Entry {
    const double* fit{};
    std::once_flag ready[2];
  };

  std::unique_ptr<Entry[]> entries_;
  std::unique_ptr<double[]> values_;
  std::size_t count_{}, aux_{}, ri_{};
  const double* metric_{};
  const double* squared_{};

 public:
  // Bound this storage by the part of the per-worker forward allocations
  // formerly reserved for VJP scratch. Never borrow from an active VJP.
  PairMetricProducts(std::size_t aux, std::size_t ri, std::span<const double> metric,
                     std::span<const double> squared, const std::vector<std::vector<double>>& fit,
                     std::span<const std::size_t> active, std::size_t extra_per_worker,
                     std::size_t workers)
      : aux_(aux), ri_(ri), metric_(metric.data()), squared_(squared.data()) {
    constexpr std::size_t limit = (std::size_t{512} << 20) / sizeof(double);
    if (!aux || !ri || !workers || !extra_per_worker || active.empty() || aux > limit / ri ||
        metric.size() / aux != aux || metric.size() % aux || squared.size() != metric.size())
      return;
    const auto available = extra_per_worker > limit / workers ? limit : extra_per_worker * workers;
    constexpr auto overhead = (sizeof(Entry) + sizeof(double) - 1) / sizeof(double);
    if (active.size() > available / (2 * aux * ri + overhead)) return;
    for (auto i : active) {
      if (i >= fit.size() || fit[i].size() != aux * ri) return;
    }
    try {
      auto entries = std::make_unique<Entry[]>(active.size());
      for (std::size_t j = 0; j < active.size(); ++j) entries[j].fit = fit[active[j]].data();
      values_.reset(new double[2 * active.size() * aux * ri]);
      entries_ = std::move(entries);
      count_ = active.size();
    } catch (const std::bad_alloc&) {
      // Optional storage only. Exceptions from an actual GEMM propagate.
    }
  }

  PairMetricProducts(const PairMetricProducts&) = delete;
  PairMetricProducts& operator=(const PairMetricProducts&) = delete;

  // The generated GEMM ABI uses a function pointer without a context argument.
  // Install only while the paired worker owns the matching immutable state.
  class Scope {
    PairMetricProducts* previous_;

   public:
    explicit Scope(PairMetricProducts& products) : previous_(current_) {
      current_ = products.count_ ? &products : nullptr;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { current_ = previous_; }
  };

  template <class Compute>
  static void apply(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k, double alpha,
                    const double* a, std::size_t lda, const double* b, std::size_t ldb, double beta,
                    double* c, std::size_t ldc, Compute compute) {
    auto* const pool = current_;
    if (pool && !ta && !tb && alpha == 1.0 && beta == 0.0 && m == pool->aux_ && k == m &&
        n == pool->ri_ && lda == k && ldb == n && ldc == n && a != c && b != c &&
        (a == pool->metric_ || a == pool->squared_)) {
      const auto which = std::size_t(a == pool->squared_);
      for (std::size_t j = 0; j < pool->count_; ++j) {
        auto& entry = pool->entries_[j];
        if (b != entry.fit) continue;
        double* slot = pool->values_.get() + (2 * j + which) * m * n;
        bool filled = false;
        std::call_once(entry.ready[which], [&] {
          compute();
          std::copy_n(c, m * n, slot);
          filled = true;
        });
        if (!filled) {
          F12ProfileScope hit("rhf_pair_dd_metric_hit");
          std::copy_n(slot, m * n, c);
        }
        return;
      }
    }
    compute();
  }

 private:
  inline static thread_local PairMetricProducts* current_{};
};

}  // namespace generativeqc::f12::detail
